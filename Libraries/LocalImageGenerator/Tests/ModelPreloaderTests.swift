import DataModels
import Dflat
import Foundation
import SQLiteDflat
import WeightsCache
import XCTest

@testable import LocalImageGenerator

final class ModelPreloaderTests: XCTestCase {
  func testSettingsSubscriptionsReleasePreloaderAndWeightsCache() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let workspace = SQLiteWorkspace(
      filePath: directory.appendingPathComponent("config.sqlite3").path,
      fileProtectionLevel: .noProtection)
    defer { workspace.shutdown(flags: .truncate) }
    let configurations = workspace.fetch(for: GenerationConfiguration.self).where(
      GenerationConfiguration.id == 0, limit: .limit(0))
    let queue = DispatchQueue(label: "ModelPreloaderTests")
    weak var releasedPreloader: ModelPreloader?
    weak var releasedWeightsCache: WeightsCache?
    autoreleasepool {
      let weightsCache = WeightsCache(maxTotalCacheSize: 1_024, memorySubsystem: .UMA)
      let preloader = ModelPreloader(
        queue: queue, weightsCache: weightsCache, configurations: configurations,
        workspace: workspace)
      releasedPreloader = preloader
      releasedWeightsCache = weightsCache
      // Drain initial subscription delivery while the caller still owns the preloader.
      queue.sync {}
      withExtendedLifetime(preloader) {}
    }
    queue.sync {}
    // A live workspace must not keep the preloader or its weights cache alive.
    withExtendedLifetime(workspace) {
      XCTAssertNil(releasedPreloader)
      XCTAssertNil(releasedWeightsCache)
    }
  }

  /// Cached weights stay as they were read, in memory or on demand, so none may outlive the JIT
  /// Weights Loading setting they were read under.
  func testChangingJITWeightsLoadingDropsCachedWeights() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let workspace = SQLiteWorkspace(
      filePath: directory.appendingPathComponent("config.sqlite3").path,
      fileProtectionLevel: .noProtection)
    defer { workspace.shutdown(flags: .truncate) }
    var dictionary = workspace.dictionary
    dictionary["external_store_v2", Int.self] = JITWeightsLoading.alwaysFully.rawValue
    dictionary["total_weights_cache", Int.self] = 1
    dictionary.synchronize()
    let configurations = workspace.fetch(for: GenerationConfiguration.self).where(
      GenerationConfiguration.id == 0, limit: .limit(0))
    let queue = DispatchQueue(label: "ModelPreloaderTests")
    let weightsCache = WeightsCache(maxTotalCacheSize: 8 << 30, memorySubsystem: .UMA)
    let preloader = ModelPreloader(
      queue: queue, weightsCache: weightsCache, configurations: configurations,
      workspace: workspace)
    func entriesAfterSetting(_ value: JITWeightsLoading) -> Int {
      dictionary["external_store_v2", Int.self] = value.rawValue
      dictionary.synchronize()
      queue.sync {}
      return queue.sync { weightsCache.count }
    }
    XCTAssertEqual(entriesAfterSetting(.alwaysFully), 0)
    var setting = JITWeightsLoading.alwaysFully
    for next in [JITWeightsLoading.never, .alwaysPartially, .automatic, .alwaysFully] {
      queue.sync { weightsCache["model"] = (size: 0, weights: []) }
      XCTAssertEqual(entriesAfterSetting(setting), 1, "\(setting) again")
      XCTAssertEqual(entriesAfterSetting(next), 0, "\(setting) to \(next)")
      setting = next
    }
    withExtendedLifetime(preloader) {}
  }
}
