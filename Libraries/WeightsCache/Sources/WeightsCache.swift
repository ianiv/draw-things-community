import Collections
import NNC

#if canImport(Metal)
  import Metal
#endif

public final class WeightsCache {
  public enum MemorySubsystem {
    case dGPU
    case UMA
  }
  struct Item: Comparable {
    var file: String
    var weights: [(key: String, value: AnyTensor)]
    var size: UInt64
    var timestamp: Int64
  }
  private var heap: Heap<Item>
  private var map: [String: Item]
  public var maxTotalCacheSize: UInt64 {  // Maximum number of items in the cache
    didSet {
      // Clear on every set, not only when the limit shrinks: setting the limit to 0 and back is
      // how a host empties the cache, and the encoded prompt should go with the weights.
      textEncoderOutput = nil
      loRAHandover = nil
      guard maxTotalCacheSize < oldValue else { return }
      evict(for: 0)  // Trigger eviction logic.
    }
  }
  public let memorySubsystem: MemorySubsystem
  /// The last prompt encoding a text encoder chose to keep (MiniMax H3 and H3 Image), as CPU
  /// tensors. Re-encoding the same prompt and references with Qwen is the slowest part of a
  /// repeated H3 run, and every run builds a new DynamicGraph, so graph tensors can't be kept.
  /// One slot is enough: the common case is generating the same prompt again.
  public var textEncoderOutput: TextEncoderOutput? = nil
  /// How many times `textEncoderOutput` was reused instead of running the text encoder.
  public var textEncoderOutputHits: Int = 0
  /// The LoRA parameters (`isLoRAParameter`) of the last model put in the cache with a LoRA key,
  /// for the next model built for the same weights and LoRAs (MiniMax H3 Image's Empty Picture
  /// Steps build a second model for the same generation). They are never cached with the weights:
  /// those are keyed by model file alone, while LoRA tensors depend on each LoRA's file and weight.
  /// Nothing here counts toward `maxTotalCacheSize`, so they are only handed over when such a model
  /// follows, and the generator removes them when a generation ends (`removeLoRAHandover`).
  private var loRAHandover:
    (file: String, loRAKey: String, weights: [(key: String, value: AnyTensor)])? = nil
  private var timestamp: Int64
  private var currentTotalSize: UInt64  // Optional: if you also have a total size limit

  public init(maxTotalCacheSize: UInt64, memorySubsystem: MemorySubsystem) {
    self.maxTotalCacheSize = maxTotalCacheSize
    self.memorySubsystem = memorySubsystem
    heap = Heap<Item>()
    map = [:]
    currentTotalSize = 0  // Initialize if tracking total size
    timestamp = 0
  }

  public subscript(file: String) -> (size: UInt64, weights: [(key: String, value: AnyTensor)])? {
    get {
      guard let item = map[file] else { return nil }
      return (size: item.size, weights: item.weights)
    }
    set {
      guard let newValue = newValue else {
        if let index = map.index(forKey: file) {
          let item = map.remove(at: index).value
          // If this exists, now loop through heap to remove.
          heap = Heap(map.values)
          currentTotalSize -= item.size
        }
        return
      }
      // If this item itself is larger than total cache size, we cannot fit.
      if newValue.size > maxTotalCacheSize {
        return
      }
      // If this item size is smaller than smallest in the cache, and we are at capacity, there is no need to insert.
      if let min = heap.min, newValue.size < min.size,
        newValue.size + currentTotalSize > maxTotalCacheSize
      {
        return
      }
      // If this item size plus the current size is larger, need to evict first.
      evict(for: newValue.size)
      timestamp += 1
      let item = Item(
        file: file, weights: newValue.weights, size: newValue.size, timestamp: timestamp)
      map[file] = item
      heap.insert(item)
      currentTotalSize += newValue.size
    }
  }

  public func remove(at file: String) -> (size: UInt64, weights: [(key: String, value: AnyTensor)])?
  {
    guard let index = map.index(forKey: file) else { return nil }
    let item = map.remove(at: index).value
    heap = Heap(map.values)
    currentTotalSize -= item.size
    return (size: item.size, weights: item.weights)
  }

  /// What a run takes beside its model's weights: MiniMax H3 Image at 4,096 pixels up to 7 GiB, for
  /// its text encoder and for sampling.
  public static let runMemory: UInt64 = 8 * 1_024 * 1_024 * 1_024

  /// Evicts models, smallest first, until `availableMemory` holds what a run is about to take:
  /// `runMemory`, and `size` for its model's weights unless they are cached under `file` already.
  /// `file` itself and the entries `isUsed` names stay.
  ///
  /// `maxTotalCacheSize` has no part in it. It bounds what stays between runs, and the cache keeps
  /// to it when the model is cached after its run; until then the model stands beside the others,
  /// whatever the limit says, and only the memory decides whether that swaps.
  public func makeRoom(
    for file: String, size: UInt64, availableMemory: UInt64, keeping isUsed: (String) -> Bool
  ) {
    let needed = Self.runMemory + (map[file] == nil ? size : 0)
    var availableMemory = availableMemory
    for item in map.values.sorted() where item.file != file && !isUsed(item.file) {
      guard availableMemory < needed else { return }
      _ = remove(at: item.file)
      availableMemory += item.size
    }
  }

  private func updateTimestamp(for file: String) {
    timestamp += 1
    map[file]?.timestamp = timestamp
    heap = Heap(map.values)
  }

  public func removeAll() {
    map.removeAll()
    heap = Heap()
    currentTotalSize = 0
    textEncoderOutput = nil
    loRAHandover = nil
  }

  public func removeLoRAHandover() {
    loRAHandover = nil
  }

  /// Whether the parameter belongs to a LoRA run separately from the model's weights: low-rank
  /// `lora_up` / `lora_down` or a LoKr factor (`LoKr.parameterName`).
  public static func isLoRAParameter(_ key: String) -> Bool {
    return key.contains("lora_down") || key.contains("lora_up") || key.contains("lokr~")
  }

  public func removeTextEncoderOutput() {
    textEncoderOutput = nil
  }

  // Evict the smallest item if the cache is over capacity
  private func evict(for size: UInt64) {
    // Define `maxTotalCacheSize` for this logic
    while currentTotalSize + size > maxTotalCacheSize {
      if let smallestItem = heap.popMin() {
        map[smallestItem.file] = nil
        currentTotalSize -= smallestItem.size
      } else {
        break  // Heap is empty
      }
    }
  }

  // Get the current number of items in the cache
  public var count: Int {
    return heap.count
  }

  // Get the current total size of items in the cache
  public var totalSize: UInt64 {
    return currentTotalSize
  }
}

extension WeightsCache {
  /// A text encoder's outputs, kept on the CPU, with the key that produced them. The key is
  /// whatever the text encoder needs to compare (its type is private to the encoder), and
  /// `tokenLengthChange` is how much the encoder changed the incoming token lengths.
  public struct TextEncoderOutput {
    public var key: AnyHashable
    public var outputs: [AnyTensor]
    public var tokenLengthChange: Int
    public init(key: AnyHashable, outputs: [AnyTensor], tokenLengthChange: Int) {
      self.key = key
      self.outputs = outputs
      self.tokenLengthChange = tokenLengthChange
    }
  }
}

extension WeightsCache.Item {
  // Conformance to Comparable for Min-Heap behavior based on 'size'
  static func < (lhs: WeightsCache.Item, rhs: WeightsCache.Item) -> Bool {
    // To make it a min-heap (smallest item at the top),
    // an item is "less than" another if its size is smaller.
    return lhs.size < rhs.size || (lhs.size == rhs.size && lhs.timestamp < rhs.timestamp)
  }

  // Conformance to Equatable (required by Comparable)
  static func == (lhs: WeightsCache.Item, rhs: WeightsCache.Item) -> Bool {
    return lhs.file == rhs.file && lhs.size == rhs.size
  }
}

extension WeightsCache {
  public func detach(_ file: String, to parameters: @autoclosure () -> Model.Parameters) -> Bool {
    switch memorySubsystem {
    case .UMA:
      guard var weights = remove(at: file)?.weights else { return false }
      let parameters = parameters()
      parameters.attach(consuming: &weights)
    case .dGPU:
      guard let weights = self[file]?.weights else { return false }
      let parameters = parameters()
      parameters.attach(from: weights)
    }
    return true
  }

  /// Moves the LoRA parameters handed over for `file` and `loRAKey` into `parameters`, and returns
  /// the names it set; the model should not read those again. Parameters handed over for anything
  /// else are dropped.
  public func detachLoRA(
    _ file: String, loRAKey: String, to parameters: @autoclosure () -> Model.Parameters
  ) -> Set<String> {
    guard let handover = loRAHandover else { return [] }
    loRAHandover = nil
    guard handover.file == file, handover.loRAKey == loRAKey else { return [] }
    var weights = handover.weights
    let names = Set(weights.map(\.key))
    parameters().attach(consuming: &weights)
    // What is left was not moved in (a name or a tensor type the model doesn't have).
    return names.subtracting(weights.map(\.key))
  }

  /// Whether a GPU weight is mapped from its file only while an operation reads it (the store codec
  /// `.externalOnDemand`). ccv's Metal backend then holds the file range in place of a buffer
  /// (`MTLFileBackedBuffer` in ccv_nnc_mps.m).
  static func isOnDemand(_ tensor: AnyTensor) -> Bool {
    #if canImport(Metal)
      guard case .GPU = tensor.kind, let data = tensor.cTensor.pointee.data.ptr else {
        return false
      }
      return !(Unmanaged<AnyObject>.fromOpaque(data).takeUnretainedValue() is MTLBuffer)
    #else
      return false
    #endif
  }

  /// Caches the model's weights under `file`, without its LoRA parameters, which are freed. With a
  /// `loRAKey` (`LoRAConfiguration.weightsCacheKey`) on a unified memory device, they are handed
  /// over to the next `detachLoRA` for the same file and key instead; moving them costs nothing
  /// there, while a discrete GPU would have to copy them out. Pass one only when the next model
  /// built can take them: until then they stay resident outside the cache's size limit.
  ///
  /// Weights read on demand (`isOnDemand`) hold no memory, so a model counts at the size of its
  /// other weights, and one that streams more than half of its bytes is not cached: there is little
  /// to keep, and at its nominal size it would evict models that are in memory. The share decides
  /// because the store decodes compressed weights (ezm7, fpzip) and those of another data type into
  /// memory even when it is asked to read them on demand. A denoiser that streams some of its layers
  /// (partial offload) passes `keepsPartlyOnDemand`, which caches it whatever the share.
  public func attach(
    _ file: String, from parameters: @autoclosure () -> Model.Parameters, loRAKey: String? = nil,
    keepsPartlyOnDemand: Bool = false
  ) {
    guard maxTotalCacheSize > 0 else { return }
    switch memorySubsystem {
    case .UMA:
      let parameters = parameters()
      var size = parameters.size  // Make sure we grab size prior to detach.
      var weights = [(key: String, value: AnyTensor)]()
      var lora = [(key: String, value: AnyTensor)]()
      var onDemandSize: UInt64 = 0
      for keyValue in parameters.detach(.GPU(0)) {
        if Self.isLoRAParameter(keyValue.key) {
          size = UInt64(max(Int(size) - keyValue.value.size, 0))
          lora.append(keyValue)
        } else {
          if Self.isOnDemand(keyValue.value) {
            size = UInt64(max(Int(size) - keyValue.value.size, 0))
            onDemandSize += UInt64(keyValue.value.size)
          }
          weights.append(keyValue)
        }
      }
      if keepsPartlyOnDemand || onDemandSize <= size {
        self[file] = (size: size, weights: weights)
      }
      if let loRAKey = loRAKey {
        loRAHandover = lora.isEmpty ? nil : (file: file, loRAKey: loRAKey, weights: lora)
      }
    case .dGPU:
      guard self[file] == nil else {
        // If already exists, nothing to attach. But we need to update the timestamp.
        updateTimestamp(for: file)
        return
      }
      let parameters = parameters()
      var size = parameters.size  // Make sure we grab size prior to detach.
      // Otherwise copy to CPU.
      let weights = parameters.detach(.CPU).filter {
        guard !Self.isLoRAParameter($0.key) else {
          size = UInt64(max(Int(size) - $0.value.size, 0))
          return false
        }
        return true
      }
      self[file] = (size: size, weights: weights)
    }
  }
}
