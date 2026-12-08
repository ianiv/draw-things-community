import DataModels
import Foundation
import WeightsCache

/// Whether the second pass of a split generation (`emptyPictureSteps`) takes over the denoiser
/// weights the first pass left in the weights cache, or reads them from disk again.
enum EmptyPictureHandover {
  /// The second pass has the shape and LoRAs of the first, so it needs about the memory the first
  /// used beyond its weights. When that is more than is available while the weights are kept, the
  /// first pass already pushed them out to swap, and taking them over brings them back page by
  /// page, which is slower than reading the file.
  ///
  /// `footprint` covers the first pass's working memory only because Metal's buffer pool keeps it
  /// after the pass. Should it ever read low, the weights are kept, as they always were.
  static func readsWeightsAgain(footprint: UInt64, weightsSize: UInt64, availableMemory: UInt64)
    -> Bool
  {
    return footprint > weightsSize && footprint - weightsSize > availableMemory
  }

  /// Removes the weights cached under `key` when `readsWeightsAgain` says so for this process now.
  /// The LoRA tensors handed over beside them stay.
  static func prepareSecondPass(cachedUnder key: String, in weightsCache: WeightsCache) {
    guard let weightsSize = weightsCache[key]?.size, let footprint = physicalFootprint(),
      readsWeightsAgain(
        footprint: footprint, weightsSize: weightsSize,
        availableMemory: DeviceCapability.availableMemory)
    else { return }
    _ = weightsCache.remove(at: key)
  }

  private static func physicalFootprint() -> UInt64? {
    #if canImport(Darwin)
      var info = task_vm_info_data_t()
      var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
      let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
          task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
      }
      return result == KERN_SUCCESS ? info.phys_footprint : nil
    #else
      return nil
    #endif
  }
}
