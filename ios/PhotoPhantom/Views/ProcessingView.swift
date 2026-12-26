// Full-screen on-device reconstruction progress UI.
// Drives `AppModel.reconstruct(store:progress:)` (→ ReconstructionService) with live progress,
// cancellation and error recovery.
import SwiftUI
import Combine
import PhotoPhantomKit

@MainActor
final class ProcessingViewModel: ObservableObject {
    @Published var progress = ReconstructionProgress(stage: "Preparing", fraction: 0, detail: "Loading session and model bundle…")
    @Published var errorMessage: String?
    @Published var isRunning = false
    @Published var started = false

    private var task: Task<Void, Never>?

    /// Starts reconstruction once. `onDone` receives the result on success; it is not called
    /// for cancellation/failure (the view handles those states).
    func start(
        appModel: AppModel,
        store: SessionStore,
        onDone: @escaping (ReconstructionResult) -> Void
    ) {
        guard !started else { return }
        started = true
        isRunning = true
        errorMessage = nil
        progress = ReconstructionProgress(stage: "Preparing", fraction: 0, detail: "Loading session and model bundle…")

        task = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let result = try await appModel.reconstruct(store: store) { update in
                    Task { @MainActor [weak self] in
                        guard let self, self.isRunning else { return }
                        self.progress = update
                    }
                }
                self.isRunning = false
                self.task = nil
                guard !Task.isCancelled else { return }
                self.progress = ReconstructionProgress(stage: "Complete", fraction: 1, detail: "Model ready")
                onDone(result)
            } catch {
                self.isRunning = false
                self.task = nil
                if Task.isCancelled { return }
                if error is CancellationError { return }
                if let reconstructionError = error as? ReconstructionError, case .cancelled = reconstructionError {
                    return
                }
                self.errorMessage = error.localizedDescription
            }
        }
    }

    /// Cancels the running task. The caller dismisses the view.
    func cancel() {
        task?.cancel()
        task = nil
        isRunning = false
    }

    /// Clears the error so `start` can run again.
    func prepareRetry() {
        task?.cancel()
        task = nil
        started = false
        errorMessage = nil
        isRunning = false
        progress = ReconstructionProgress(stage: "Preparing", fraction: 0, detail: "Loading session and model bundle…")
    }

    deinit {
        task?.cancel()
    }
}

struct ProcessingView: View {
    let store: SessionStore
    let title: String
    /// Called when reconstruction succeeds (result) or when the user backs out (nil).
    var onDone: (ReconstructionResult?) -> Void

    @EnvironmentObject private var appModel: AppModel
    @StateObject private var model = ProcessingViewModel()

    var body: some View {
        ZStack {
            backgroundGradient.ignoresSafeArea()

            VStack(spacing: 22) {
                Spacer(minLength: 12)
                header
                if let error = model.errorMessage {
                    errorCard(error)
                } else {
                    progressRing
                    stageText
                }
                Spacer(minLength: 12)
                controls
            }
            .padding(.horizontal, 26)
            .padding(.vertical, 22)
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(true)
        .onAppear {
            model.start(appModel: appModel, store: store) { result in
                onDone(result)
            }
        }
    }

    // MARK: Subviews

    private var backgroundGradient: some View {
        LinearGradient(
            colors: [
                Color(red: 0.06, green: 0.07, blue: 0.14),
                Color(red: 0.12, green: 0.07, blue: 0.22),
                Color.black,
            ],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    private var header: some View {
        VStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color.accentColor, Color.purple],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 64, height: 64)
                Image(systemName: model.errorMessage == nil ? "cube.transparent.fill" : "exclamationmark.triangle.fill")
                    .font(.system(size: 28, weight: .semibold))
                    .foregroundStyle(.white)
            }
            Text(title)
                .font(.title3.weight(.bold))
                .foregroundStyle(.white)
                .lineLimit(2)
                .multilineTextAlignment(.center)
            Text("On-device reconstruction")
                .font(.caption)
                .foregroundStyle(.white.opacity(0.6))
        }
    }

    private var fraction: Double {
        min(max(model.progress.fraction, 0), 1)
    }

    private var progressRing: some View {
        ZStack {
            Circle()
                .stroke(Color.white.opacity(0.1), lineWidth: 14)
            Circle()
                .trim(from: 0, to: CGFloat(max(fraction, 0.004)))
                .stroke(
                    AngularGradient(
                        colors: [Color.accentColor, Color.purple, Color.pink, Color.accentColor],
                        center: .center
                    ),
                    style: StrokeStyle(lineWidth: 14, lineCap: .round)
                )
                .rotationEffect(.degrees(-90))
                .animation(.easeInOut(duration: 0.3), value: fraction)
            VStack(spacing: 2) {
                Text("\(Int((fraction * 100).rounded()))%")
                    .font(.system(size: 36, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(.white)
                    .contentTransition(.numericText())
                Text("complete")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.55))
            }
        }
        .frame(width: 180, height: 180)
    }

    private var stageText: some View {
        VStack(spacing: 6) {
            Text(model.progress.stage.isEmpty ? "Working…" : model.progress.stage)
                .font(.headline)
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)
            if !model.progress.detail.isEmpty {
                Text(model.progress.detail)
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.65))
                    .multilineTextAlignment(.center)
                    .lineLimit(4)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if model.progress.fraction <= 0 && model.isRunning {
                ProgressView()
                    .tint(.white)
                    .padding(.top, 4)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 4)
    }

    private func errorCard(_ message: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: "xmark.octagon.fill")
                .font(.system(size: 34))
                .foregroundStyle(.red)
            Text("Reconstruction failed")
                .font(.headline)
                .foregroundStyle(.white)
            Text(message)
                .font(.footnote)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(20)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    private var controls: some View {
        VStack(spacing: 12) {
            if model.errorMessage != nil {
                Button {
                    model.prepareRetry()
                    model.start(appModel: appModel, store: store) { result in
                        onDone(result)
                    }
                } label: {
                    Label("Try Again", systemImage: "arrow.clockwise")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .buttonStyle(.plain)

                Button {
                    onDone(nil)
                } label: {
                    Text("Back to scans")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(.white.opacity(0.75))
                        .padding(.vertical, 6)
                }
                .buttonStyle(.plain)
            } else {
                Button {
                    model.cancel()
                    onDone(nil)
                } label: {
                    Text("Cancel")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(Color.white.opacity(0.12), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .buttonStyle(.plain)

                Text("Keep the app open while the model runs. Inference happens entirely on this iPhone.")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.5))
                    .multilineTextAlignment(.center)
            }
        }
    }
}
