// PhotoPhantom — on-device 3D capture & reconstruction (iOS 27+).
// App target: SwiftUI + ARKit + Core AI runtime. No Core AI symbols live here;
// reconstruction is reached through the `ReconstructionService` contract.
import SwiftUI

@main
struct PhotoPhantomApp: App {
    @StateObject private var appModel = AppModel()

    var body: some Scene {
        WindowGroup {
            HomeView()
                .environmentObject(appModel)
                .tint(.accentColor)
        }
    }
}
