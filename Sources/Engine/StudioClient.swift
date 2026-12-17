import Foundation

/// Result downloaded from PhotoPhantom Studio M5 server after PhotogrammetrySession or VGGT-1B reconstruction.
struct StudioReconstructionResult {
    let engine: String
    let widthMeters: Float
    let depthMeters: Float
    let heightMeters: Float
    let areaSqMeters: Float
    let triangleCount: Int
}

/// Auto-discovers PhotoPhantom Studio on Mac M5 over Wi-Fi/Hotspot/Bonjour and runs Tier-2 Studio HD reconstruction.
final class StudioClient {
    static let shared = StudioClient()
    static let customURLKey = "PhotoPhantomStudioCustomURL"

    private init() {}

    var customURLString: String {
        get { UserDefaults.standard.string(forKey: Self.customURLKey) ?? "" }
        set { UserDefaults.standard.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines), forKey: Self.customURLKey) }
    }

    private func candidateURLs() -> [String] {
        var list: [String] = []
        let custom = customURLString
        if !custom.isEmpty {
            list.append(custom.hasSuffix("/") ? String(custom.dropLast()) : custom)
        }
        list.append(contentsOf: [
            "http://192.168.100.122:8787",
            "http://4669.local:8787",
            "http://172.20.10.4:8787"
        ])
        return Array(NSOrderedSet(array: list)) as? [String] ?? list
    }

    /// Probes candidate Mac Studio endpoints in parallel with a 1.5s timeout and returns the first healthy base URL.
    func discoverStudioURL() async -> String? {
        let candidates = candidateURLs()
        return await withTaskGroup(of: String?.self) { group in
            for base in candidates {
                group.addTask {
                    guard let url = URL(string: "\(base)/api/health") else { return nil }
                    var req = URLRequest(url: url, timeoutInterval: 1.5)
                    req.httpMethod = "GET"
                    guard let (data, resp) = try? await URLSession.shared.data(for: req),
                          let http = resp as? HTTPURLResponse, http.statusCode == 200,
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                          (obj["status"] as? String) == "ok" else {
                        return nil
                    }
                    return base
                }
            }
            for await found in group {
                if let f = found {
                    group.cancelAll()
                    return f
                }
            }
            return nil
        }
    }

    /// Uploads sharp HD photo_*.jpg frames from a scan directory to Mac M5 Studio, polls progress,
    /// and atomically replaces model.usdz with the Studio HD result.
    func reconstructOnStudio(
        baseURL: String,
        scanDirectory: URL,
        mode: ScanMode,
        arkitBounds: [String: Float],
        progressHandler: @escaping (Double, String) -> Void
    ) async throws -> StudioReconstructionResult {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(at: scanDirectory, includingPropertiesForKeys: nil)) ?? []
        let photoURLs = files
            .filter { $0.lastPathComponent.hasPrefix("photo_") && $0.lastPathComponent.lowercased().hasSuffix(".jpg") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        guard photoURLs.count >= 2 else {
            throw NSError(domain: "PhotoPhantom.Studio", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Need at least 2 captured HD photos for Studio HD reconstruction."
            ])
        }

        progressHandler(0.05, "Uploading \(photoURLs.count) HD photos to PhotoPhantom Studio M5...")

        let boundary = "----PhotoPhantomStudio-\(UUID().uuidString)"
        var body = Data()

        func appendField(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        appendField("mode", mode.rawValue)
        if let boundsData = try? JSONSerialization.data(withJSONObject: arkitBounds),
           let boundsStr = String(data: boundsData, encoding: .utf8) {
            appendField("arkit_bounds_json", boundsStr)
        }
        let kfURL = scanDirectory.appendingPathComponent("keyframes.json")
        if let kfData = try? Data(contentsOf: kfURL),
           let kfStr = String(data: kfData, encoding: .utf8) {
            appendField("keyframes_json", kfStr)
        }

        for pURL in photoURLs {
            guard let imgData = try? Data(contentsOf: pURL) else { continue }
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"photos\"; filename=\"\(pURL.lastPathComponent)\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
            body.append(imgData)
            body.append("\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        guard let postURL = URL(string: "\(baseURL)/api/studio/reconstruct") else {
            throw NSError(domain: "PhotoPhantom.Studio", code: -2, userInfo: [NSLocalizedDescriptionKey: "Invalid Studio URL"])
        }
        var postReq = URLRequest(url: postURL, timeoutInterval: 60)
        postReq.httpMethod = "POST"
        postReq.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        postReq.httpBody = body

        let (respData, respHTTP) = try await URLSession.shared.data(for: postReq)
        guard let http = respHTTP as? HTTPURLResponse, http.statusCode == 200,
              let json = try? JSONSerialization.jsonObject(with: respData) as? [String: Any],
              let jobID = json["job_id"] as? String else {
            throw NSError(domain: "PhotoPhantom.Studio", code: -3, userInfo: [
                NSLocalizedDescriptionKey: "Failed to queue Studio reconstruction job."
            ])
        }

        // Poll status until done or failed
        guard let statusURL = URL(string: "\(baseURL)/api/studio/status/\(jobID)") else {
            throw NSError(domain: "PhotoPhantom.Studio", code: -4, userInfo: [NSLocalizedDescriptionKey: "Invalid status URL"])
        }

        while true {
            try await Task.sleep(nanoseconds: 750_000_000)
            let (sData, _) = try await URLSession.shared.data(from: statusURL)
            guard let st = try? JSONSerialization.jsonObject(with: sData) as? [String: Any],
                  let statusStr = st["status"] as? String else { continue }
            let prog = (st["progress"] as? Double) ?? 0.1
            let stage = (st["stage"] as? String) ?? "Reconstructing on Studio M5..."
            progressHandler(min(0.95, 0.10 + 0.85 * prog), stage)

            if statusStr == "done" {
                break
            } else if statusStr == "failed" {
                let err = (st["error"] as? String) ?? "Unknown Studio reconstruction failure"
                throw NSError(domain: "PhotoPhantom.Studio", code: -5, userInfo: [NSLocalizedDescriptionKey: err])
            }
        }

        // Download Studio USDZ & Metrics JSON
        progressHandler(0.96, "Downloading Studio HD model.usdz...")
        let usdzDest = scanDirectory.appendingPathComponent("model.usdz")
        let tmpDest = scanDirectory.appendingPathComponent("_studio_model.usdz")
        if let usdzURL = URL(string: "\(baseURL)/api/studio/result/\(jobID)/model.usdz") {
            let (dlData, dlResp) = try await URLSession.shared.data(from: usdzURL)
            if let http = dlResp as? HTTPURLResponse, http.statusCode == 200, dlData.count > 10_000 {
                try dlData.write(to: tmpDest)
                try? fm.removeItem(at: usdzDest)
                try fm.moveItem(at: tmpDest, to: usdzDest)
            }
        }

        var engine = "PhotoPhantom Studio M5"
        var widthM = arkitBounds["widthMeters"] ?? 0.3
        var depthM = arkitBounds["depthMeters"] ?? 0.3
        var heightM = arkitBounds["heightMeters"] ?? 0.3
        var areaSqM = arkitBounds["areaSqMeters"] ?? 0.1
        var tris = 25_000

        if let mURL = URL(string: "\(baseURL)/api/studio/result/\(jobID)/metrics.json"),
           let (mData, _) = try? await URLSession.shared.data(from: mURL),
           let mObj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] {
            if let e = mObj["engine"] as? String, !e.isEmpty { engine = e }
            if let w = mObj["widthMeters"] as? Double, w > 0.02 { widthM = Float(w) }
            if let d = mObj["depthMeters"] as? Double, d > 0.02 { depthM = Float(d) }
            if let h = mObj["heightMeters"] as? Double, h > 0.02 { heightM = Float(h) }
            if let a = mObj["areaSqMeters"] as? Double, a > 0.01 { areaSqM = Float(a) }
            if let t = mObj["triangleCount"] as? Int, t > 0 { tris = t }
        }

        progressHandler(1.0, "Studio HD Ready (\(engine))!")
        return StudioReconstructionResult(
            engine: engine,
            widthMeters: widthM,
            depthMeters: depthM,
            heightMeters: heightM,
            areaSqMeters: areaSqM,
            triangleCount: tris
        )
    }
}
