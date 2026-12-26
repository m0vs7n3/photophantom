// Lead-owned app service contract for on-device reconstruction (Phase 2).
import Foundation
import PhotoPhantomKit

public protocol ReconstructionService: Sendable {
    func reconstruct(
        store: SessionStore,
        modelDirectory: URL,
        progress: @escaping @Sendable (ReconstructionProgress) -> Void
    ) async throws -> ReconstructionResult
}
