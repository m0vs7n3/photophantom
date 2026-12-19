import SwiftUI

@main
struct WeScanApp: App {
    init() {
        #if DEBUG
        if ProcessInfo.processInfo.arguments.contains("-moge3selfcheck") {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                MoGe3PriorPass.runSelfCheck()
            }
        }
        #endif
    }

    var body: some Scene {
        WindowGroup {
            HomeView()
        }
    }
}
