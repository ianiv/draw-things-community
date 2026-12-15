import DataModels
import Diffusion
import DiffusionUNetWrapper
import Foundation
import NNC
import WeightsCache
import XCTest

@testable import LocalImageGenerator

final class MiniMaxH3ImageScheduleTests: XCTestCase {
  /// No file at this path, so `MiniMaxH3Layout.load(filePath:isImage:)` gives the release layout.
  private let filePath = NSTemporaryDirectory() + "minimax-h3-image-schedule-\(UUID().uuidString)"
  private let floor = MiniMaxH3Layout.imageSigmaGrid[5]

  private func sampler(
    _ type: SamplerType, version: ModelVersion = .minimaxH3Image,
    scheduler: Denoiser.Scheduler = .samplerDefault
  ) -> any Sampler<Float, UNetWrapper<Float>> {
    LocalImageGenerator.sampler(
      from: type, isCfgEnabled: false, filePath: filePath, modifier: .none,
      version: version, audioShiftRatio: 1, qkNorm: true, dualAttentionLayers: [],
      distilledGuidanceLayers: 0, activationQkScaling: [:], activationProjScaling: [:],
      activationFfnProjUpScaling: [:], activationFfnScaling: [:], usesFlashAttention: .none,
      objective: .u(conditionScale: 1_000), upcastAttention: false, externalOnDemand: false,
      injectControls: false, injectT2IAdapters: false, injectAttentionKV: false,
      injectIPAdapterLengths: [], lora: [], isGuidanceEmbedEnabled: false,
      isQuantizedModel: false, canRunLoRASeparately: false, stochasticSamplingGamma: 0.3,
      conditioning: .timestep, parameterization: .rf(.init()),
      tiledDiffusion: .init(isEnabled: false, tileSize: .init(width: 0, height: 0), tileOverlap: 0),
      teaCache: .init(coefficients: (0, 0, 0, 1, 0), steps: 0...0, threshold: 0, maxSkipSteps: 0),
      causalInference: (0, pad: 0), cfgZeroStar: .init(isEnabled: false, zeroInitSteps: 0),
      isBF16: false, weightsCache: .init(maxTotalCacheSize: 0, memorySubsystem: .UMA),
      scheduler: scheduler, of: Float.self)
  }

  /// The sigma each step starts from.
  private func sigmas(
    _ sampler: any Sampler<Float, UNetWrapper<Float>>, steps: Int, shift: Double = 1
  ) -> [Double] {
    (0..<steps).map {
      Double(
        sampler.noiseScaleFactor(at: Float($0), sampling: Sampling(steps: steps, shift: shift)))
    }
  }

  private func shifted(_ sigma: Double, _ shift: Double) -> Double {
    shift * sigma / (1 + (shift - 1) * sigma)
  }

  func testTrailingScheduleIsRemappedOntoTheGridFloor() {
    // Trailing at 8 steps is 1, 0.875 … 0.125; its nonzero sigmas go linearly onto [floor, 1].
    let scale = (1 - floor) / (1 - 0.125)
    let expected = (0..<8).map { floor + (Double(8 - $0) / 8 - 0.125) * scale }
    for type in [SamplerType.dPMPP2MTrailing, .eulerATrailing] {
      for shift in [1.0, 3.0] {
        let actual = sigmas(sampler(type), steps: 8, shift: shift)
        XCTAssertEqual(actual.count, expected.count)
        for (a, e) in zip(actual, expected) {
          XCTAssertEqual(a, shifted(e, shift), accuracy: 1e-5, "\(type) shift \(shift)")
        }
      }
    }
  }

  func testSamplersOwnSchedulesNeverGoBelowTheGridFloor() {
    let types: [SamplerType] = [
      .dPMPP2MTrailing, .DPMPP2MAYS, .eulerA, .eulerATrailing, .eulerAAYS, .DDIM, .PLMS,
      .dPMPPSDETrailing, .DPMPPSDEAYS, .uniPC, .uniPCAYS, .uniPCTrailing, .TCD, .tCDTrailing,
      .eulerASubstep, .dPMPPSDESubstep,
    ]
    for type in types {
      for steps in [4, 8, 20] {
        for shift in [1.0, 3.0] {
          let actual = sigmas(sampler(type), steps: steps, shift: shift)
          let nonzero = actual.filter { $0 > 1e-6 }
          XCTAssertFalse(nonzero.isEmpty, "\(type) @\(steps) shift \(shift)")
          XCTAssertGreaterThanOrEqual(
            nonzero.min() ?? 0, shifted(floor, shift) - 1e-5, "\(type) @\(steps) shift \(shift)")
          XCTAssertEqual(
            zip(actual, actual.dropFirst()).allSatisfy { $0 >= $1 }, true,
            "\(type) @\(steps) shift \(shift): \(actual)")
        }
      }
    }
  }

  func testDDIMTrailingKeepsTheGrid() {
    let sampler = sampler(.dDIMTrailing)
    XCTAssertTrue(
      sampler is DDIMSampler<Float, UNetWrapper<Float>, Denoiser.RFSigmaGridDiscretization>)
    let actual = sigmas(sampler, steps: 6)
    for (a, e) in zip(actual, MiniMaxH3Layout.imageSigmaGrid.dropLast()) {
      XCTAssertEqual(a, e, accuracy: 1e-5)
    }
  }

  func testOtherModelsKeepTheTrailingSchedule() {
    let actual = sigmas(sampler(.dPMPP2MTrailing, version: .qwenImage), steps: 8, shift: 3)
    for (a, e) in zip(actual, (0..<8).map { Double(8 - $0) / 8 }) {
      XCTAssertEqual(a, shifted(e, 3), accuracy: 1e-5)
    }
  }
}
