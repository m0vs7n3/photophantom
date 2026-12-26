// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PhotoPhantomKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "PhotoPhantomKit", targets: ["PhotoPhantomKit"]),
    ],
    targets: [
        .target(
            name: "PhotoPhantomKit",
            path: "Sources/PhotoPhantomKit"
        ),
        .testTarget(
            name: "PhotoPhantomKitTests",
            dependencies: ["PhotoPhantomKit"],
            path: "Tests/PhotoPhantomKitTests"
        ),
    ]
)
