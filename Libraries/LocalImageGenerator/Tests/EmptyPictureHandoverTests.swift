import XCTest

@testable import LocalImageGenerator

final class EmptyPictureHandoverTests: XCTestCase {
  private let mebibyte: UInt64 = 1_024 * 1_024
  private let gibibyte: Double = 1_024 * 1_024 * 1_024

  private func readsWeightsAgain(footprint: Double, weights: UInt64, available: Double) -> Bool {
    return EmptyPictureHandover.readsWeightsAgain(
      footprint: UInt64(footprint * gibibyte), weightsSize: weights * mebibyte,
      availableMemory: UInt64(available * gibibyte))
  }

  // Footprint, cached denoiser and available memory between the passes, measured on a 48 GB Mac
  // with MiniMax H3 Image (8-bit) at Empty Picture Steps 1.

  func testReadsAgainAt16MPWithLoKr() {
    XCTAssertTrue(readsWeightsAgain(footprint: 31.9, weights: 18_402, available: 10.9))
    XCTAssertTrue(readsWeightsAgain(footprint: 31.9, weights: 18_402, available: 8.2))
  }

  func testKeepsAt16MPWithoutLoRA() {
    XCTAssertFalse(readsWeightsAgain(footprint: 23.9, weights: 18_399, available: 14.8))
  }

  func testKeepsAt1024x1536WithLoKr() {
    XCTAssertFalse(readsWeightsAgain(footprint: 24.0, weights: 18_402, available: 16.0))
  }

  func testKeepsAt1024x1536WithoutLoRA() {
    XCTAssertFalse(readsWeightsAgain(footprint: 20.7, weights: 18_399, available: 16.8))
  }

  func testKeepsWhenFootprintReadsBelowTheWeights() {
    XCTAssertFalse(readsWeightsAgain(footprint: 12, weights: 18_402, available: 0))
  }
}
