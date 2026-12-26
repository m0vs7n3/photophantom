// Runtime telemetry helpers (thermal state + process memory footprint).
import Foundation
#if canImport(Darwin)
import Darwin
#endif

enum RuntimeTelemetry {
    /// Current process physical footprint (`phys_footprint` from `task_vm_info`)
    /// in MiB, sampled at stage boundaries to track a peak. Returns nil off-Darwin
    /// or if the kernel call fails.
    static func currentFootprintMB() -> Double? {
        #if canImport(Darwin)
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result: kern_return_t = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPointer, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
        #else
        return nil
        #endif
    }

    /// `ProcessInfo.thermalState` as a stable lowercase name.
    static func currentThermalStateName() -> String {
        #if canImport(Darwin)
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
        #else
        return "unknown"
        #endif
    }

    /// Whether the device reports `.critical` thermal state (stop long work).
    static func isThermalStateCritical() -> Bool {
        #if canImport(Darwin)
        return ProcessInfo.processInfo.thermalState == .critical
        #else
        return false
        #endif
    }
}
