import DataModels
import Diffusion
import DiffusionUNetWrapper
import Foundation
import NNC
import WeightsCache
import XCTest

@testable import LocalImageGenerator

final class Ideogram4SamplerTests: XCTestCase {
  private func sampler(
    version: ModelVersion = .ideogram4_6, type: SamplerType = .dDIMTrailing,
    scheduler: Denoiser.Scheduler = .samplerDefault, imagePixels: Int? = 1_024 * 1_024
  ) -> any Sampler<Float, UNetWrapper<Float>> {
    LocalImageGenerator.sampler(
      from: type, isCfgEnabled: false, filePath: "ideogram4-sampler-test.ckpt",
      modifier: version == .ideogram4_6 ? .kontext : .none,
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
      scheduler: scheduler, imagePixels: imagePixels, of: Float.self)
  }

  private func runsLogitNormal(_ sampler: any Sampler<Float, UNetWrapper<Float>>) -> Bool {
    sampler is DDIMSampler<Float, UNetWrapper<Float>, Denoiser.LogitNormalDiscretization>
  }

  func testIdeogram46DDIMTrailingRunsItsLogitNormalSchedule() {
    let sampler = sampler()
    XCTAssertTrue(runsLogitNormal(sampler))
    // Step 1's scale is 1 - sigma, the second point of the 1024² schedule (0.99106).
    XCTAssertEqual(
      Double(sampler.sampleScaleFactor(at: 1, sampling: Sampling(steps: 12, shift: 1))),
      1 - 0.99106063063486349, accuracy: 1e-5)
  }

  func testOtherSamplersSchedulersAndModelsKeepTheirSchedules() {
    XCTAssertFalse(runsLogitNormal(sampler(version: .ideogram4)))
    XCTAssertFalse(runsLogitNormal(sampler(type: .eulerA)))
    XCTAssertFalse(runsLogitNormal(sampler(scheduler: .karras)))
    XCTAssertFalse(runsLogitNormal(sampler(imagePixels: nil)))
  }
}

extension Ideogram4SamplerTests {
  func testScheduleRuleMatchesTheSamplerItPicks() {
    let cases: [(ModelVersion, SamplerType, Denoiser.Scheduler)] = [
      (.ideogram4_6, .dDIMTrailing, .samplerDefault), (.ideogram4, .dDIMTrailing, .samplerDefault),
      (.ideogram4_6, .eulerA, .samplerDefault), (.ideogram4_6, .dDIMTrailing, .karras),
    ]
    for (version, type, scheduler) in cases {
      XCTAssertEqual(
        LocalImageGenerator.usesIdeogram4_6Schedule(
          version: version, sampler: type, scheduler: scheduler),
        runsLogitNormal(sampler(version: version, type: type, scheduler: scheduler)))
    }
    XCTAssertFalse(
      LocalImageGenerator.usesIdeogram4_6Schedule(
        version: .flux1, sampler: .dDIMTrailing, scheduler: .samplerDefault))
  }
}
