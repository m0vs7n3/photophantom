// NDArray helpers for the on-device Core AI runtime.
//
// Adapted from Apple's `coreai-models` Swift runtime helper
// `swift/Sources/CoreAIShared/Runtime/NDArray+Helpers.swift`
// (Copyright 2026 Apple Inc., BSD-3-Clause license, see
// https://opensource.org/licenses/BSD-3-Clause). Only the public Core AI
// framework API is used (`NDArray`, `NDArrayDescriptor`, `InferenceFunction`).
// Modifications for PhotoPhantom:
//   - throwing float fill / zero-fill helpers with clear error messages instead
//     of `preconditionFailure`, so bad assets surface as `ReconstructionError`
//     instead of crashing the app;
//   - typed read helpers that honour non-contiguous hardware-aligned strides;
//   - support for Float16 / Float32 inputs and outputs only (the LingBot assets
//     are exported in fp16, optionally fp32).
import Foundation
import CoreAI
import PhotoPhantomKit

// MARK: - Strides / layout

/// Resolve concrete preferred strides for a descriptor and concrete shape.
/// Uses `NDArrayDescriptor.resolvingDynamicDimensions(_:).preferredStrides` so
/// views respect hardware alignment constraints (4D+ tensors may be padded).
func resolvedStrides(descriptor: NDArrayDescriptor, shape: [Int]) throws -> [Int] {
    guard descriptor.shape.count == shape.count else {
        throw ReconstructionError.inferenceFailed(
            "Descriptor rank mismatch: expected \(shape.count) dims, got \(descriptor.shape.count)")
    }
    let resolved = descriptor.resolvingDynamicDimensions(shape)
    return resolved.preferredStrides
}

/// Product of the elements of a `Span<Int>` (used for flat capacity from an
/// NDArray shape; `Span` is not a `Sequence`).
extension Span where Element == Int {
    var product: Int {
        var result = 1
        for i in 0..<count {
            result *= self[i]
        }
        return result
    }
}

/// Whether a shape + stride pair is a contiguous row-major layout.
func isContiguousRowMajor(shape: Span<Int>, strides: Span<Int>) -> Bool {
    let rank = shape.count
    var expectedStride = 1
    for d in (0..<rank).reversed() {
        if strides[d] != expectedStride { return false }
        expectedStride *= shape[d]
    }
    return true
}

/// Logical element count of an NDArray (product of its shape).
func elementCount(of array: NDArray) -> Int {
    // `array.shape` is a Sequence (Swift Array or Span), so reduce works.
    array.shape.reduce(1) { $0 * $1 }
}

/// Logical element count of an NDArrayDescriptor (product of its shape; a
/// dynamic dimension contributes its (negative/zero) declared value, so only
/// use this on fully static descriptors).
func elementCount(of descriptor: NDArrayDescriptor) -> Int {
    descriptor.shape.reduce(1) { $0 * $1 }
}

// MARK: - Typed fills (stride aware)

/// Fill an NDArray from a collection of elements in logical row-major order.
func fillNDArray<T: BitwiseCopyable>(
    _ array: inout NDArray, as type: T.Type, with elements: some Collection<T>
) {
    let count = elements.count
    var iterator = elements.makeIterator()
    fillNDArray(&array, as: type, count: count) { _ in
        guard let next = iterator.next() else {
            preconditionFailure("fillNDArray: collection ended before count \(count)")
        }
        return next
    }
}

/// Fill `count` logical elements of `array` using a closure `index -> value`.
/// Handles GPU-aligned padded strides in 4D+ tensors.
/// - Precondition: `count` must not exceed the logical element count.
func fillNDArray<T: BitwiseCopyable>(
    _ array: inout NDArray, as type: T.Type, count: Int, using generator: (Int) -> T
) {
    var view = array.mutableView(as: type)
    view.withUnsafeMutablePointer { ptr, shape, strides in
        let capacity = shape.product
        precondition(count <= capacity, "fillNDArray: count \(count) exceeds array capacity \(capacity)")

        if isContiguousRowMajor(shape: shape, strides: strides) {
            for i in 0..<count { ptr[i] = generator(i) }
            return
        }
        let rank = shape.count
        var indices = [Int](repeating: 0, count: rank)
        for i in 0..<count {
            var offset = 0
            for d in 0..<rank { offset += indices[d] * strides[d] }
            ptr[offset] = generator(i)
            var dim = rank - 1
            while dim >= 0 {
                indices[dim] += 1
                if indices[dim] < shape[dim] { break }
                indices[dim] = 0
                dim -= 1
            }
        }
    }
}

/// Fill an NDArray from `[Float]` values, converting to the array's own scalar
/// type (`float16` or `float32`). The exported graph's input dtype is fixed by
/// the asset (fp16 exports expose fp16 inputs), so never assume Float32 layout.
func fillFloatNDArray(_ array: inout NDArray, with elements: [Float]) throws {
    try fillFloatNDArray(&array, count: elements.count) { elements[$0] }
}

/// Slice overload (indices are relative to the slice's own `startIndex`).
func fillFloatNDArray(_ array: inout NDArray, with elements: ArraySlice<Float>) throws {
    let base = elements.startIndex
    try fillFloatNDArray(&array, count: elements.count) { elements[base + $0] }
}

/// Fill `count` logical elements converting each generated `Float` to the
/// array's scalar type. Throws instead of trapping on unsupported dtypes.
func fillFloatNDArray(
    _ array: inout NDArray, count: Int? = nil, using generator: (Int) -> Float
) throws {
    let total = count ?? elementCount(of: array)
    guard total >= 0, total <= elementCount(of: array) else {
        throw ReconstructionError.inferenceFailed(
            "fillFloatNDArray: requested \(total) elements but NDArray holds \(elementCount(of: array))")
    }
    switch array.scalarType {
    case .float16:
        fillNDArray(&array, as: Float16.self, count: total) { Float16(generator($0)) }
    case .float32:
        fillNDArray(&array, as: Float.self, count: total) { generator($0) }
    default:
        throw ReconstructionError.inferenceFailed(
            "fillFloatNDArray: unsupported NDArray scalar type \(array.scalarType) (expected float16 or float32)")
    }
}

/// Zero every logical element of `array` in place without allocating a host
/// temporary buffer (used to zero-init KV-cache states of ~40 MB each).
func zeroNDArray(_ array: inout NDArray) throws {
    let total = elementCount(of: array)
    switch array.scalarType {
    case .float16:
        fillNDArray(&array, as: Float16.self, count: total) { _ in Float16(0) }
    case .float32:
        fillNDArray(&array, as: Float.self, count: total) { _ in 0 }
    default:
        throw ReconstructionError.inferenceFailed(
            "zeroNDArray: unsupported NDArray scalar type \(array.scalarType) (expected float16 or float32)")
    }
}

// MARK: - Typed reads (stride aware)

/// Read `count` logical elements from an NDArray into a new Array in row-major
/// order, honouring padded / non-contiguous strides.
/// - Precondition: `count` must not exceed the logical element count.
func readNDArray<T: BitwiseCopyable>(_ array: NDArray, as type: T.Type, count: Int) -> [T] {
    array.view(as: type).withUnsafePointer { ptr, shape, strides in
        let capacity = shape.product
        precondition(count <= capacity, "readNDArray: count \(count) exceeds array capacity \(capacity)")

        if isContiguousRowMajor(shape: shape, strides: strides) {
            return Array(UnsafeBufferPointer(start: ptr, count: count))
        }
        let rank = shape.count
        var result = [T]()
        result.reserveCapacity(count)
        var indices = [Int](repeating: 0, count: rank)
        for _ in 0..<count {
            var offset = 0
            for d in 0..<rank { offset += indices[d] * strides[d] }
            result.append(ptr[offset])
            var dim = rank - 1
            while dim >= 0 {
                indices[dim] += 1
                if indices[dim] < shape[dim] { break }
                indices[dim] = 0
                dim -= 1
            }
        }
        return result
    }
}

/// Read all logical elements of an NDArray into a new Array.
func readNDArray<T: BitwiseCopyable>(_ array: NDArray, as type: T.Type) -> [T] {
    readNDArray(array, as: type, count: elementCount(of: array))
}

/// Flatten any Float16 / Float32 NDArray to `[Float]` in row-major order.
/// Always dispatch on the array's own scalar type: output dtype can differ
/// from the input dtype declared in the manifest.
func readFloatNDArray(_ array: NDArray) throws -> [Float] {
    let count = elementCount(of: array)
    switch array.scalarType {
    case .float16:
        return readNDArray(array, as: Float16.self, count: count).map { Float($0) }
    case .float32:
        return readNDArray(array, as: Float.self, count: count)
    default:
        throw ReconstructionError.inferenceFailed(
            "readFloatNDArray: unsupported NDArray scalar type \(array.scalarType) (expected float16 or float32)")
    }
}

/// Fill an NDArray of shape `[n, 1, H, W]` (or any shape) from `[Float]`.
func fillFloatNDArray(_ array: inout NDArray, withSliceOf values: [Float], offset: Int, count: Int) throws {
    guard offset >= 0, count >= 0, offset + count <= values.count else {
        throw ReconstructionError.inferenceFailed(
            "fillFloatNDArray slice out of range: offset \(offset), count \(count), source \(values.count)")
    }
    try fillFloatNDArray(&array, count: count) { values[offset + $0] }
}
