import DataModels
import Foundation
import LLM
import WeightsCache

/// Frees memory for a run before it loads anything.
enum WeightsRoom {
  /// Evicts cached models `modelFilePath`'s run doesn't use while it lacks memory. Call it before
  /// the text encoding. `suffix` is the sampler's: the denoiser is cached under both.
  ///
  /// `otherFilePaths` are the run's other weights files, such as its text encoders. Their entries
  /// stay, also when another model put them there, and so do the ones cached for parts of the
  /// model's own file (`:[fixed]`): evicting them would only make this run read them again.
  static func make(
    for modelFilePath: String, suffix: String, otherFilePaths: [String],
    in weightsCache: WeightsCache, availableMemory: UInt64 = DeviceCapability.availableMemory
  ) {
    weightsCache.makeRoom(
      for: modelFilePath + suffix, size: TensorData.fileSize(for: modelFilePath),
      availableMemory: availableMemory
    ) { key in
      if key.hasPrefix(modelFilePath + ":") {
        // A second copy of the denoiser, for a run with TeaCache.
        return !key.hasSuffix(":[teacache]")
      }
      return otherFilePaths.contains { key == $0 || key.hasPrefix($0 + ":") }
    }
  }
}
