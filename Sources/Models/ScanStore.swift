import Foundation
import Combine

/// Local filesystem persistence under Documents/Scans/ for completed PhotoPhantom projects.
final class ScanStore: ObservableObject {
    @Published private(set) var scans: [ScanRecord] = []

    let baseDirectory: URL

    init(baseDirectory: URL? = nil) {
        if let custom = baseDirectory {
            self.baseDirectory = custom
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            self.baseDirectory = docs.appendingPathComponent("Scans", isDirectory: true)
        }
        try? FileManager.default.createDirectory(at: self.baseDirectory, withIntermediateDirectories: true)
        reload()
    }

    func scanDirectory(for id: String) -> URL {
        baseDirectory.appendingPathComponent(id, isDirectory: true)
    }

    func fileURL(scanID: String, filename: String) -> URL {
        scanDirectory(for: scanID).appendingPathComponent(filename)
    }

    func reload() {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(
            at: baseDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: .skipsHiddenFiles
        ) else {
            DispatchQueue.main.async { self.scans = [] }
            return
        }

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var loaded: [ScanRecord] = []
        for dir in dirs {
            let metaURL = dir.appendingPathComponent("metadata.json")
            guard let data = try? Data(contentsOf: metaURL),
                  let rec = try? decoder.decode(ScanRecord.self, from: data) else { continue }
            loaded.append(rec)
        }
        loaded.sort { $0.createdAt > $1.createdAt }
        DispatchQueue.main.async {
            self.scans = loaded
        }
    }

    func save(_ record: ScanRecord) {
        let dir = scanDirectory(for: record.id)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(record) {
            try? data.write(to: dir.appendingPathComponent("metadata.json"))
        }
        reload()
    }

    func linkPair(firstID: String, secondID: String) {
        if var a = scans.first(where: { $0.id == firstID }) {
            a.pairedComparisonID = secondID
            save(a)
        }
        if var b = scans.first(where: { $0.id == secondID }) {
            b.pairedComparisonID = firstID
            save(b)
        }
    }

    func rename(scanID: String, newName: String) {
        let trimmed = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        guard var rec = scans.first(where: { $0.id == scanID }) else { return }
        rec.name = trimmed
        save(rec)
    }

    func delete(_ record: ScanRecord) {
        let dir = scanDirectory(for: record.id)
        try? FileManager.default.removeItem(at: dir)
        reload()
    }

    func loadFloorPlan(for record: ScanRecord) -> CADFloorPlan? {
        let url = fileURL(scanID: record.id, filename: record.floorPlanJSONFilename)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(CADFloorPlan.self, from: data)
    }
}
