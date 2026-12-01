import Foundation

/// Downloads a file as ranged GETs over parallel lanes, verifying each block into a resume
/// manifest (`.partial.map`) as it lands.
///
/// Each lane has its own `URLSession`. A host that speaks HTTP/2 (Hugging Face's CDN does)
/// multiplexes every request from one session onto a single TCP connection, whatever
/// `httpMaximumConnectionsPerHost` says, and when that one connection degrades nothing replaces
/// it: a 40 GB download was seen sitting at 2 MB/s for half an hour while a fresh connection got
/// 40+ MB/s. Separate sessions don't share connection pools, so lanes really are parallel
/// connections, and a lane that falls far behind the others gets a new session (and with it a new
/// connection) from the watchdog.
///
/// When the probe was redirected (the Hub's `/resolve/` answers with a 302 to a signed CDN URL),
/// ranged GETs go straight to the redirect's target, re-resolved before it expires or when it's
/// refused. The manifest stays keyed on `remoteUrl`, the stable URL.
final class SegmentedResumableDownloaderBackend: NSObject, DownloadBackend {
  /// Lanes, the slow-lane watchdog and retry timing.
  struct Tuning {
    /// Parallel ranged GETs, each on its own session and so its own connection.
    var maximumLanes = 8
    /// How often the watchdog compares lanes.
    var watchdogInterval: TimeInterval = 5
    /// A block younger than this is never called slow: it may still be in its first byte.
    var slowBlockMinimumAge: TimeInterval = 15
    /// A lane is slow when its rate over the last watchdog interval is below this fraction of
    /// the median of the other active lanes. Relative, so a slow link (every lane slow) never
    /// recycles anything.
    var slowLaneRatio: Double = 0.25
    /// Fewer active lanes than this give no meaningful median, so nothing is recycled.
    var minimumLanesForRecycle = 3
    /// A lane is recycled at most once per this interval, so a bad route can't thrash.
    var laneRecycleInterval: TimeInterval = 60
    /// Delay before a block that failed on the network (or came back short) is tried again.
    var transientRetryDelay: TimeInterval = 2
    /// Backoff for 429/503 without `Retry-After`, doubling up to `maximumBackoff`.
    var initialBackoff: TimeInterval = 2
    var maximumBackoff: TimeInterval = 60
    /// How long before a signed URL's expiry it's resolved again.
    var refreshLeadTime: TimeInterval = 300
    /// A signed URL living less than this (by this device's clock) isn't refreshed ahead.
    var minimumRefreshLifetime: TimeInterval = 60
  }

  private let remoteUrl: URL
  private let localUrl: URL
  private let sha256: String?
  private let probe: URLDownloadProbe
  private let headers: [String: String]
  private let handler: ResumableDownloader.ProgressHandler
  private let partUrl: URL
  private let manifestUrl: URL
  private let tuning: Tuning
  private let statistics: SegmentedDownloadStatistics?
  private let lock = NSLock()
  /// Every lane session delivers its callbacks here, one at a time, and so does the watchdog.
  private let callbackQueue = DispatchQueue(label: "org.drawthings.segmented-downloader")
  private let delegateQueue: OperationQueue

  private var file: RandomAccessFile? = nil
  private var manifest: SegmentedDownloadManifest? = nil
  private var claimedBlocks: [Bool] = []
  private var lanes: [Lane] = []
  /// Keyed by the task object: `taskIdentifier` is only unique within one session, and every
  /// lane has its own.
  private var activeDownloads: [ObjectIdentifier: ActiveBlockDownload] = [:]
  private var verifiedBytes: Int64 = 0
  private var isCancelling = false
  private var isFinalizing = false
  private var isScheduling = false
  private var didFinish = false

  /// Where ranged GETs go: `remoteUrl`, or the probe's redirect target.
  private var rangeURL: URL
  private var rangeHeaders: [String: String]
  /// Bumped whenever `rangeURL` is resolved again, so a refusal of an older URL doesn't count
  /// against the new one.
  private var rangeURLGeneration = 0
  private var rangeURLCameFromRefusal = false
  private var rangeURLHasWorked = false
  private var refreshDate: Date? = nil
  /// When the current redirect target stops working; a failed refresh retries until then.
  private var rangeURLExpiry: Date? = nil
  private var needsResolve = false
  /// The pending resolve answers a refusal, so new ranges wait for it. A refresh ahead of
  /// expiry runs alongside them instead.
  private var resolveAfterRefusal = false
  private var isResolving = false
  private var resolvingForRefusal = false
  private var resolveSession: URLSession? = nil
  private var resolveNotBefore: Date? = nil
  private var resolveBackoff: TimeInterval = 0

  /// No new ranged GET starts before this (a 429/503 asked every lane to wait).
  private var notBefore: Date? = nil
  private var backoff: TimeInterval = 0
  private var lastThrottleDate: Date? = nil
  /// Blocks that failed transiently wait here before another lane picks them up.
  private var blockNotBefore: [Int: Date] = [:]
  private var wakeDate: Date? = nil
  private var watchdog: DispatchSourceTimer? = nil
  private var lastWatchdogTick = Date()

  init(
    remoteUrl: URL,
    localUrl: URL,
    sha256: String?,
    probe: URLDownloadProbe,
    headers: [String: String] = [:],
    tuning: Tuning = Tuning(),
    resolveDelay: TimeInterval? = nil,
    statistics: SegmentedDownloadStatistics? = nil,
    handler: @escaping ResumableDownloader.ProgressHandler
  ) {
    self.remoteUrl = remoteUrl
    self.localUrl = localUrl
    self.sha256 = sha256
    self.probe = probe
    self.headers = headers
    self.tuning = tuning
    self.statistics = statistics
    self.handler = handler
    self.partUrl = localUrl.appendingPathExtension("partial")
    self.manifestUrl = localUrl.appendingPathExtension("partial.map")
    let rangeURL = Self.rangeURL(for: probe, remoteUrl: remoteUrl)
    self.rangeURL = rangeURL
    self.rangeHeaders = RedirectHeaderPolicy.headers(headers, for: rangeURL, original: remoteUrl)
    let now = Date()
    if rangeURL.absoluteString != remoteUrl.absoluteString {
      self.refreshDate = Self.refreshDate(
        for: rangeURL, resolvedAt: now, leadTime: tuning.refreshLeadTime,
        minimumLifetime: tuning.minimumRefreshLifetime)
      self.rangeURLExpiry = signedURLExpiry(rangeURL)
    }
    self.resolveNotBefore = resolveDelay.map { now.addingTimeInterval($0) }
    let delegateQueue = OperationQueue()
    delegateQueue.maxConcurrentOperationCount = 1
    delegateQueue.name = "org.drawthings.segmented-downloader"
    self.delegateQueue = delegateQueue
    super.init()
    delegateQueue.underlyingQueue = callbackQueue
  }

  func start() {
    do {
      try FileManager.default.createDirectory(
        at: localUrl.deletingLastPathComponent(), withIntermediateDirectories: true)
      let preparedState = try prepareState()
      lock.lock()
      guard !isCancelling, !didFinish else {
        lock.unlock()
        return
      }
      file = preparedState.file
      manifest = preparedState.manifest
      claimedBlocks = Array(repeating: false, count: preparedState.manifest.completedBlocks.count)
      verifiedBytes = preparedState.verifiedBytes
      let laneCount = max(
        1, min(tuning.maximumLanes, preparedState.manifest.completedBlocks.count))
      lanes = (0..<laneCount).map { _ in Lane() }
      let shouldFinalize = verifiedBytes == probe.expectedLength
      if !shouldFinalize && laneCount >= tuning.minimumLanesForRecycle {
        startWatchdogLocked()
      }
      lock.unlock()

      if shouldFinalize {
        completeDownload()
      } else {
        if preparedState.verifiedBytes > 0 {
          handler(preparedState.verifiedBytes, probe.expectedLength, false, nil)
        }
        scheduleMoreTasks()
      }
    } catch {
      fail(ResumableDownloader.DownloadError.local(error))
    }
  }

  func cancel() {
    lock.lock()
    guard !isCancelling, !didFinish else {
      lock.unlock()
      return
    }
    isCancelling = true
    isScheduling = false
    let teardown = teardownLocked()
    lock.unlock()

    for task in teardown.tasks {
      task.cancel()
    }
    for session in teardown.sessions {
      session.invalidateAndCancel()
    }
  }
}

/// What a segmented download did, for tests.
final class SegmentedDownloadStatistics {
  struct Counts {
    var sessionsCreated = 0
    var lanesUsed: Set<Int> = []
    var laneRecycles = 0
    var resolves = 0
    /// The lanes each session (by identity) carried tasks for.
    var sessionLanes: [ObjectIdentifier: Set<Int>] = [:]
    /// Times a new task had the same `taskIdentifier` as one already running in another lane.
    var taskIdentifierCollisions = 0
  }

  private let lock = NSLock()
  private var storage = Counts()

  var counts: Counts {
    lock.lock()
    defer { lock.unlock() }
    return storage
  }

  func update(_ body: (inout Counts) -> Void) {
    lock.lock()
    body(&storage)
    lock.unlock()
  }
}

extension SegmentedResumableDownloaderBackend {
  fileprivate final class Lane {
    var session: URLSession? = nil
    var task: ObjectIdentifier? = nil
    /// Bytes received since the watchdog last looked.
    var windowBytes: Int64 = 0
    var lastRecycle: Date? = nil
  }

  fileprivate final class ActiveBlockDownload {
    let assignment: DownloadBlockAssignment
    let task: URLSessionDataTask
    let lane: Int
    let rangeURLGeneration: Int
    let usedRedirectTarget: Bool
    let startDate: Date
    var data: Data
    var receivedBytes: Int64

    init(
      assignment: DownloadBlockAssignment, task: URLSessionDataTask, lane: Int,
      rangeURLGeneration: Int, usedRedirectTarget: Bool, startDate: Date
    ) {
      self.assignment = assignment
      self.task = task
      self.lane = lane
      self.rangeURLGeneration = rangeURLGeneration
      self.usedRedirectTarget = usedRedirectTarget
      self.startDate = startDate
      self.data = Data()
      self.data.reserveCapacity(assignment.length)
      self.receivedBytes = 0
    }
  }

  /// New manifests only: an existing one keeps the block size it was made with.
  static func defaultBlockSize(for expectedLength: Int64) -> Int64 {
    switch expectedLength {
    case ..<(128 * 1024 * 1024):
      return 1 * 1024 * 1024
    case ..<(1024 * 1024 * 1024):
      return 2 * 1024 * 1024
    // Each range pays a first-byte wait (150–340 ms to the Hub's CDN), so large files take large
    // ranges to keep that small next to the body. 8 lanes × 32 MiB is the peak in flight.
    case ..<(8 * 1024 * 1024 * 1024):
      return 16 * 1024 * 1024
    default:
      return 32 * 1024 * 1024
    }
  }

  /// The probe's redirect target when there was one and it isn't a downgrade from https.
  static func rangeURL(for probe: URLDownloadProbe, remoteUrl: URL) -> URL {
    guard let finalURL = probe.finalURL,
      finalURL.absoluteString != remoteUrl.absoluteString,
      let scheme = finalURL.scheme?.lowercased(),
      scheme == "https" || scheme == remoteUrl.scheme?.lowercased()
    else { return remoteUrl }
    return finalURL
  }

  /// When to resolve a signed URL again: `leadTime` before it expires, or halfway through its
  /// life if that's later. Nil for an unsigned URL, or one that by this device's clock lives
  /// under `minimumLifetime` (clock skew, or a URL too short-lived to refresh ahead): a refusal
  /// re-resolves those instead.
  static func refreshDate(
    for url: URL, resolvedAt: Date, leadTime: TimeInterval, minimumLifetime: TimeInterval = 60
  ) -> Date? {
    guard let expiry = signedURLExpiry(url) else { return nil }
    let lifetime = expiry.timeIntervalSince(resolvedAt)
    guard lifetime.isFinite, lifetime >= minimumLifetime else { return nil }
    return resolvedAt.addingTimeInterval(max(lifetime - leadTime, lifetime / 2))
  }

  fileprivate func prepareState() throws -> (
    file: RandomAccessFile, manifest: SegmentedDownloadManifest, verifiedBytes: Int64
  ) {
    let manifest = try loadOrCreateManifest()
    let file = try RandomAccessFile(url: partUrl, length: manifest.expectedLength)
    excludeFromBackup(partUrl)
    excludeFromBackup(manifestUrl)

    var validatedManifest = manifest
    var verifiedBytes: Int64 = 0
    for index in validatedManifest.completedBlocks.indices
    where validatedManifest.completedBlocks[index] {
      guard let digest = validatedManifest.blockDigests[index] else {
        validatedManifest.completedBlocks[index] = false
        continue
      }
      let assignment = blockAssignment(index: index, blockSize: validatedManifest.blockSize)
      let blockDigest = try sha256Digest(
        forFileAt: partUrl, offset: assignment.offset, length: Int64(assignment.length))
      if blockDigest == digest {
        verifiedBytes += Int64(assignment.length)
      } else {
        validatedManifest.completedBlocks[index] = false
        validatedManifest.blockDigests[index] = nil
      }
    }

    if validatedManifest != manifest {
      try saveManifest(validatedManifest)
    }
    return (file, validatedManifest, verifiedBytes)
  }

  fileprivate func loadOrCreateManifest() throws -> SegmentedDownloadManifest {
    let decoder = PropertyListDecoder()
    if FileManager.default.fileExists(atPath: manifestUrl.path),
      let data = try? Data(contentsOf: manifestUrl),
      let manifest = try? decoder.decode(SegmentedDownloadManifest.self, from: data),
      manifestMatchesProbe(manifest)
    {
      if fileSize(at: partUrl) == manifest.expectedLength {
        return manifest
      }
    }

    try? FileManager.default.removeItem(at: manifestUrl)
    try? FileManager.default.removeItem(at: partUrl)

    let blockSize = Int(Self.defaultBlockSize(for: probe.expectedLength))
    let blockCount = Int((probe.expectedLength + Int64(blockSize) - 1) / Int64(blockSize))
    let manifest = SegmentedDownloadManifest(
      version: SegmentedDownloadManifest.currentVersion,
      remoteURL: remoteUrl.absoluteString,
      expectedLength: probe.expectedLength,
      blockSize: blockSize,
      etag: probe.etag,
      lastModified: probe.lastModified,
      completedBlocks: Array(repeating: false, count: blockCount),
      blockDigests: Array(repeating: nil, count: blockCount))
    try saveManifest(manifest)
    return manifest
  }

  fileprivate func manifestMatchesProbe(_ manifest: SegmentedDownloadManifest) -> Bool {
    guard manifest.version == SegmentedDownloadManifest.currentVersion else { return false }
    guard manifest.remoteURL == remoteUrl.absoluteString else { return false }
    guard manifest.expectedLength == probe.expectedLength else { return false }
    guard manifest.completedBlocks.count == manifest.blockDigests.count else { return false }
    if let etag = probe.etag, let manifestETag = manifest.etag, etag != manifestETag {
      return false
    }
    if let lastModified = probe.lastModified,
      let manifestLastModified = manifest.lastModified,
      lastModified != manifestLastModified
    {
      return false
    }
    return true
  }

  fileprivate func saveManifest(_ manifest: SegmentedDownloadManifest) throws {
    let encoder = PropertyListEncoder()
    encoder.outputFormat = .binary
    let data = try encoder.encode(manifest)
    try data.write(to: manifestUrl, options: .atomic)
  }

  fileprivate func blockAssignment(index: Int, blockSize: Int) -> DownloadBlockAssignment {
    let offset = Int64(index * blockSize)
    let remaining = Int(probe.expectedLength - offset)
    return DownloadBlockAssignment(index: index, offset: offset, length: min(blockSize, remaining))
  }

  fileprivate var isAliveLocked: Bool {
    !isCancelling && !isFinalizing && !didFinish
  }

  fileprivate var isHoldingForResolveLocked: Bool {
    (isResolving && resolvingForRefusal) || (needsResolve && resolveAfterRefusal)
  }

  fileprivate var usesRedirectTargetLocked: Bool {
    rangeURL.absoluteString != remoteUrl.absoluteString
  }

  fileprivate func downloadLocked(for task: URLSessionTask) -> ActiveBlockDownload? {
    guard let download = activeDownloads[ObjectIdentifier(task)], download.task === task else {
      return nil
    }
    return download
  }

  /// Frees `download`'s lane and hands its block back, after `retryDate` if given.
  fileprivate func releaseLocked(_ download: ActiveBlockDownload, retryDate: Date? = nil) {
    let key = ObjectIdentifier(download.task)
    activeDownloads[key] = nil
    if download.lane < lanes.count, lanes[download.lane].task == key {
      lanes[download.lane].task = nil
    }
    claimedBlocks[download.assignment.index] = false
    if let retryDate {
      blockNotBefore[download.assignment.index] = retryDate
    }
  }

  /// Stops everything and hands back what to cancel outside the lock.
  fileprivate func teardownLocked() -> (tasks: [URLSessionDataTask], sessions: [URLSession]) {
    let tasks = activeDownloads.values.map(\.task)
    var sessions = lanes.compactMap(\.session)
    if let resolveSession {
      sessions.append(resolveSession)
    }
    activeDownloads.removeAll()
    for lane in lanes {
      lane.task = nil
      lane.session = nil
    }
    resolveSession = nil
    watchdog?.cancel()
    watchdog = nil
    return (tasks, sessions)
  }

  fileprivate func nextAssignmentLocked(now: Date) -> DownloadBlockAssignment? {
    guard let manifest else { return nil }
    for index in manifest.completedBlocks.indices
    where !manifest.completedBlocks[index] && !claimedBlocks[index] {
      if let retryDate = blockNotBefore[index] {
        guard retryDate <= now else { continue }
        blockNotBefore[index] = nil
      }
      claimedBlocks[index] = true
      return blockAssignment(index: index, blockSize: manifest.blockSize)
    }
    return nil
  }

  fileprivate func displayProgressLocked() -> Int64 {
    let activeBytes = activeDownloads.values.reduce(Int64(0)) { partialResult, download in
      partialResult + download.receivedBytes
    }
    return min(probe.expectedLength, verifiedBytes + activeBytes)
  }

  fileprivate func makeLaneSessionLocked() -> URLSession {
    let configuration = URLSessionConfiguration.default
    // One connection per lane; the parallelism comes from the lanes.
    configuration.httpMaximumConnectionsPerHost = 1
    configuration.waitsForConnectivity = true
    statistics?.update { $0.sessionsCreated += 1 }
    return URLSession(configuration: configuration, delegate: self, delegateQueue: delegateQueue)
  }

  /// Runs `scheduleMoreTasks` at `date`, for a pause (backoff, a delayed block, a resolve
  /// waiting out a rate limit) that no completion would otherwise end.
  fileprivate func armWakeLocked(at date: Date) {
    if let wakeDate, wakeDate <= date {
      return
    }
    wakeDate = date
    let delay = max(0, date.timeIntervalSinceNow)
    callbackQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
      guard let self else { return }
      self.lock.lock()
      if self.wakeDate == date {
        self.wakeDate = nil
      }
      self.lock.unlock()
      self.scheduleMoreTasks()
    }
  }

  fileprivate func scheduleMoreTasks() {
    lock.lock()
    guard !isScheduling, isAliveLocked else {
      lock.unlock()
      return
    }
    isScheduling = true
    lock.unlock()

    while true {
      lock.lock()
      guard isAliveLocked else {
        isScheduling = false
        lock.unlock()
        return
      }
      let now = Date()
      if manifest?.completedBlocks.allSatisfy({ $0 }) ?? false {
        let shouldFinalize = activeDownloads.isEmpty
        if shouldFinalize {
          isFinalizing = true
        }
        isScheduling = false
        lock.unlock()
        if shouldFinalize {
          completeDownload()
        }
        return
      }
      if !needsResolve, !isResolving, let refreshDate, refreshDate <= now {
        needsResolve = true
      }
      var shouldResolve = false
      if needsResolve && !isResolving {
        if let resolveNotBefore, resolveNotBefore > now {
          armWakeLocked(at: resolveNotBefore)
        } else {
          needsResolve = false
          isResolving = true
          resolvingForRefusal = resolveAfterRefusal
          resolveAfterRefusal = false
          shouldResolve = true
        }
      }
      // After a refusal, hold new ranges until the URL is resolved again (the ones in flight
      // carry on). A refresh ahead of expiry doesn't hold anything: the URL still works.
      if isHoldingForResolveLocked {
        isScheduling = false
        lock.unlock()
        if shouldResolve {
          resolve()
        }
        return
      }
      if shouldResolve {
        lock.unlock()
        resolve()
        continue
      }
      if let notBefore, notBefore > now {
        armWakeLocked(at: notBefore)
        isScheduling = false
        lock.unlock()
        return
      }
      guard let laneIndex = lanes.firstIndex(where: { $0.task == nil }) else {
        isScheduling = false
        lock.unlock()
        return
      }
      guard let assignment = nextAssignmentLocked(now: now) else {
        if let retryDate = blockNotBefore.values.min() {
          armWakeLocked(at: retryDate)
        }
        isScheduling = false
        lock.unlock()
        return
      }

      let lane = lanes[laneIndex]
      let session: URLSession
      if let laneSession = lane.session {
        session = laneSession
      } else {
        session = makeLaneSessionLocked()
        lane.session = session
      }
      var request = URLRequest(url: rangeURL, headers: rangeHeaders)
      request.setValue(
        "bytes=\(assignment.offset)-\(assignment.offset + Int64(assignment.length) - 1)",
        forHTTPHeaderField: "Range")
      if let etag = probe.etag {
        request.setValue(etag, forHTTPHeaderField: "If-Range")
      } else if let lastModified = probe.lastModified {
        request.setValue(lastModified, forHTTPHeaderField: "If-Range")
      }

      let task = session.dataTask(with: request)
      if let statistics {
        let collides = activeDownloads.values.contains {
          $0.task.taskIdentifier == task.taskIdentifier
        }
        statistics.update {
          $0.lanesUsed.insert(laneIndex)
          $0.sessionLanes[ObjectIdentifier(session), default: []].insert(laneIndex)
          if collides {
            $0.taskIdentifierCollisions += 1
          }
        }
      }
      let download = ActiveBlockDownload(
        assignment: assignment, task: task, lane: laneIndex,
        rangeURLGeneration: rangeURLGeneration, usedRedirectTarget: usesRedirectTargetLocked,
        startDate: now)
      activeDownloads[ObjectIdentifier(task)] = download
      lane.task = ObjectIdentifier(task)
      lock.unlock()
      task.resume()
    }
  }

  /// Hands `download`'s block back to be fetched again (after `delay`, if given) and refills
  /// its lane.
  fileprivate func requeue(_ download: ActiveBlockDownload, delay: TimeInterval?) {
    lock.lock()
    guard downloadLocked(for: download.task) === download else {
      lock.unlock()
      return
    }
    releaseLocked(download, retryDate: delay.map { Date().addingTimeInterval($0) })
    let isAlive = isAliveLocked
    lock.unlock()
    if isAlive {
      scheduleMoreTasks()
    }
  }

  fileprivate func handleCompletion(for task: URLSessionTask, error: Error?) {
    if let error = error as? NSError {
      handleFailure(for: task, error: error)
      return
    }

    let activeFile: RandomAccessFile
    let download: ActiveBlockDownload
    lock.lock()
    guard let activeDownload = downloadLocked(for: task) else {
      lock.unlock()
      return
    }
    download = activeDownload
    let assignment = download.assignment
    let data = download.data
    guard isAliveLocked else {
      releaseLocked(download)
      lock.unlock()
      return
    }
    guard let file else {
      releaseLocked(download)
      lock.unlock()
      fail(ResumableDownloader.DownloadError.unexpected)
      return
    }
    activeFile = file
    lock.unlock()

    guard data.count == assignment.length else {
      requeue(download, delay: tuning.transientRetryDelay)
      return
    }

    do {
      try activeFile.write(data, at: assignment.offset)
      let digest = sha256Digest(data)

      var manifestToSave: SegmentedDownloadManifest
      lock.lock()
      guard isAliveLocked, downloadLocked(for: task) === download else {
        if downloadLocked(for: task) === download {
          releaseLocked(download)
        }
        lock.unlock()
        return
      }
      guard var manifest else {
        releaseLocked(download)
        lock.unlock()
        fail(ResumableDownloader.DownloadError.unexpected)
        return
      }
      manifest.completedBlocks[assignment.index] = true
      manifest.blockDigests[assignment.index] = digest
      manifestToSave = manifest
      do {
        try saveManifest(manifestToSave)
      } catch {
        lock.unlock()
        throw error
      }
      releaseLocked(download)
      self.manifest = manifestToSave
      verifiedBytes += Int64(assignment.length)
      let progress = displayProgressLocked()
      let shouldFinalize =
        activeDownloads.isEmpty && manifestToSave.completedBlocks.allSatisfy { $0 }
      if shouldFinalize {
        isFinalizing = true
      }
      lock.unlock()

      if shouldFinalize {
        completeDownload()
      } else {
        handler(progress, probe.expectedLength, false, nil)
        scheduleMoreTasks()
      }
    } catch {
      fail(ResumableDownloader.DownloadError.local(error))
    }
  }

  fileprivate func handleFailure(for task: URLSessionTask, error: NSError) {
    lock.lock()
    let download = downloadLocked(for: task)
    lock.unlock()
    // A task this backend cancelled (recycled lane, refused or throttled range) was released
    // before it was cancelled, so it isn't found here.
    guard let download else { return }

    if error.domain == NSURLErrorDomain, error.code == URLError.cancelled.rawValue {
      requeue(download, delay: tuning.transientRetryDelay)
      return
    }

    if isTransientDownloadError(error) {
      requeue(download, delay: tuning.transientRetryDelay)
      return
    }

    fail(ResumableDownloader.DownloadError.local(error))
  }

  /// The next pause after a 429/503: the server's `Retry-After` (at least 1 s, so `0` or a past
  /// date can't set every lane hammering) the first time, else `initialBackoff`; then double
  /// for each consecutive one, never shorter than what the server asked.
  fileprivate func escalatedBackoff(_ current: TimeInterval, response: HTTPURLResponse?, now: Date)
    -> TimeInterval
  {
    let serverDelay = response?.value(forHTTPHeaderField: "Retry-After")
      .flatMap { retryAfterDelay($0, now: now) }
      .map { max(1, $0) }
    let next =
      current == 0
      ? (serverDelay ?? tuning.initialBackoff) : min(tuning.maximumBackoff, current * 2)
    return max(next, serverDelay ?? 0)
  }

  /// A 429 or 503: every lane waits (`escalatedBackoff`) and the next 206 resets the backoff.
  /// Before, each block slept 2 s on its own while other lanes' completions refilled the slot at
  /// once, so nothing really waited.
  fileprivate func throttleLocked(_ response: HTTPURLResponse, now: Date) {
    // Other lanes' requests were already in flight when the pause began; their refusals don't
    // escalate it.
    if let notBefore, notBefore > now {
      return
    }
    backoff = escalatedBackoff(backoff, response: response, now: now)
    notBefore = now.addingTimeInterval(backoff)
    lastThrottleDate = now
  }

  /// A 401, 403 or 410 from the redirect target: its signature most likely expired (or is tied
  /// to an address this device no longer has). Resolve `remoteUrl` again, once for all lanes,
  /// and retry the block. Only a URL that was just resolved because of a refusal and is refused
  /// too ends the download with the status, so a gated repo or a bad token still reads as one.
  fileprivate func handleRefusal(of download: ActiveBlockDownload, status: Int) {
    lock.lock()
    guard downloadLocked(for: download.task) === download else {
      lock.unlock()
      return
    }
    releaseLocked(download)
    guard isAliveLocked else {
      lock.unlock()
      return
    }
    if download.rangeURLGeneration < rangeURLGeneration {
      lock.unlock()
      scheduleMoreTasks()
      return
    }
    if isResolving {
      // A refresh already under way now answers this refusal: hold new ranges for it.
      resolvingForRefusal = true
      lock.unlock()
      scheduleMoreTasks()
      return
    }
    if needsResolve {
      resolveAfterRefusal = true
      lock.unlock()
      scheduleMoreTasks()
      return
    }
    if rangeURLCameFromRefusal && !rangeURLHasWorked {
      // A fresh target refused too. Some signed URLs only work for the method they were signed
      // for (SigV4 binds it) or the address that asked, so a HEAD's target can refuse every GET.
      // Send ranges to `remoteUrl` and let each follow its own redirect, as before ranges went
      // straight to the target; only a refusal of that (not a redirect target) fails the download.
      rangeURL = remoteUrl
      rangeHeaders = headers
      rangeURLGeneration += 1
      rangeURLHasWorked = false
      refreshDate = nil
      rangeURLExpiry = nil
      lock.unlock()
      scheduleMoreTasks()
      return
    }
    needsResolve = true
    resolveAfterRefusal = true
    lock.unlock()
    scheduleMoreTasks()
  }

  /// HEADs `remoteUrl` again (with the caller's headers, following the redirect) for a fresh
  /// redirect target. Called with `isResolving` set.
  fileprivate func resolve() {
    let session = URLSession(configuration: .default)
    let redirectPolicy = RedirectHeaderPolicy()
    var request = URLRequest(url: remoteUrl, headers: headers)
    request.httpMethod = "HEAD"
    let task = session.dataTask(with: request) { [weak self] _, response, error in
      session.finishTasksAndInvalidate()
      self?.handleResolve(response: response, error: error, resolveWait: redirectPolicy.resolveWait)
    }
    task.delegate = redirectPolicy
    lock.lock()
    guard isAliveLocked, isResolving else {
      lock.unlock()
      session.invalidateAndCancel()
      return
    }
    resolveSession = session
    lock.unlock()
    statistics?.update { $0.resolves += 1 }
    task.resume()
  }

  fileprivate func handleResolve(response: URLResponse?, error: Error?, resolveWait: TimeInterval?)
  {
    lock.lock()
    guard isAliveLocked, isResolving else {
      lock.unlock()
      return
    }
    isResolving = false
    let forRefusal = resolvingForRefusal
    resolvingForRefusal = false
    resolveSession = nil
    let now = Date()
    if let resolveWait {
      let date = now.addingTimeInterval(resolveWait)
      resolveNotBefore = max(resolveNotBefore ?? date, date)
    }
    lock.unlock()

    // Why a resolve didn't produce a URL, when that isn't the file changing.
    enum Failure {
      case retry(HTTPURLResponse?)
      case fail(Error)
    }
    var failure: Failure? = nil
    var fresh: URLDownloadProbe? = nil
    if let error = error as? NSError {
      if isTransientDownloadError(error)
        || (error.domain == NSURLErrorDomain && error.code == URLError.cancelled.rawValue)
      {
        failure = .retry(nil)
      } else {
        failure = .fail(ResumableDownloader.DownloadError.local(error))
      }
    } else if let httpResponse = response as? HTTPURLResponse {
      let status = httpResponse.statusCode
      if !(200..<300).contains(status) {
        // 401/403/404 among the failures: the repo is gated, the token is wrong or the file is
        // gone.
        failure =
          isTransientHTTPStatusCode(status)
          ? .retry(httpResponse) : .fail(ResumableDownloader.DownloadError.server(status))
      } else if let probe = URLDownloadProbe(httpResponse: httpResponse) {
        fresh = probe
      } else {
        failure = .fail(ResumableDownloader.DownloadError.unexpected)
      }
    } else {
      failure = .fail(ResumableDownloader.DownloadError.unexpected)
    }

    if let failure {
      if forRefusal {
        switch failure {
        case .retry(let response):
          retryResolve(after: response)
        case .fail(let error):
          fail(error)
        }
      } else {
        // A refresh ahead of expiry: the current URL still works, so nothing fails. Try again
        // later, until it expires; after that a refusal resolves it the usual way.
        retryRefresh(after: response as? HTTPURLResponse, now: now)
      }
      return
    }
    guard let fresh else { return }
    // A different length or validator means the file changed under the download: stop rather
    // than mix two versions. The manifest won't match the next probe, so it starts over.
    guard fresh.expectedLength == probe.expectedLength, fresh.etag == probe.etag else {
      fail(ResumableDownloader.DownloadError.unexpected)
      return
    }
    if let lastModified = probe.lastModified, let freshLastModified = fresh.lastModified,
      lastModified != freshLastModified
    {
      fail(ResumableDownloader.DownloadError.unexpected)
      return
    }

    let url = Self.rangeURL(for: fresh, remoteUrl: remoteUrl)
    lock.lock()
    guard isAliveLocked else {
      lock.unlock()
      return
    }
    rangeURL = url
    rangeHeaders = RedirectHeaderPolicy.headers(headers, for: url, original: remoteUrl)
    rangeURLGeneration += 1
    rangeURLCameFromRefusal = forRefusal
    rangeURLHasWorked = false
    if usesRedirectTargetLocked {
      refreshDate = Self.refreshDate(
        for: url, resolvedAt: now, leadTime: tuning.refreshLeadTime,
        minimumLifetime: tuning.minimumRefreshLifetime)
      rangeURLExpiry = signedURLExpiry(url)
    } else {
      refreshDate = nil
      rangeURLExpiry = nil
    }
    resolveBackoff = 0
    lock.unlock()
    scheduleMoreTasks()
  }

  fileprivate func retryResolve(after response: HTTPURLResponse?) {
    lock.lock()
    let now = Date()
    resolveBackoff = escalatedBackoff(resolveBackoff, response: response, now: now)
    let date = now.addingTimeInterval(resolveBackoff)
    resolveNotBefore = max(resolveNotBefore ?? date, date)
    needsResolve = true
    resolveAfterRefusal = true
    lock.unlock()
    scheduleMoreTasks()
  }

  /// Schedules another refresh after a failed one, while the current URL hasn't expired.
  fileprivate func retryRefresh(after response: HTTPURLResponse?, now: Date) {
    lock.lock()
    resolveBackoff = escalatedBackoff(resolveBackoff, response: response, now: now)
    let date = now.addingTimeInterval(resolveBackoff)
    if let rangeURLExpiry, date < rangeURLExpiry {
      refreshDate = date
      armWakeLocked(at: date)
    } else {
      refreshDate = nil
    }
    lock.unlock()
  }

  fileprivate func startWatchdogLocked() {
    let timer = DispatchSource.makeTimerSource(queue: callbackQueue)
    timer.schedule(
      deadline: .now() + tuning.watchdogInterval, repeating: tuning.watchdogInterval)
    timer.setEventHandler { [weak self] in
      self?.recycleSlowLane()
    }
    lastWatchdogTick = Date()
    watchdog = timer
    timer.resume()
  }

  /// Replaces the session of a lane that has fallen far behind the others, which drops its
  /// connection, and hands its block back. URLSession never gives up on a connection that is
  /// slow but alive, and on HTTP/2 every request in the session would stay on it.
  fileprivate func recycleSlowLane() {
    lock.lock()
    guard isAliveLocked else {
      lock.unlock()
      return
    }
    let now = Date()
    let elapsed = now.timeIntervalSince(lastWatchdogTick)
    lastWatchdogTick = now
    var rates: [(lane: Int, rate: Double, download: ActiveBlockDownload)] = []
    for (index, lane) in lanes.enumerated() {
      if let key = lane.task, let download = activeDownloads[key], elapsed > 0 {
        rates.append((index, Double(lane.windowBytes) / elapsed, download))
      }
      lane.windowBytes = 0
    }
    let isPaused = (notBefore.map { $0 > now } ?? false) || isHoldingForResolveLocked
    guard rates.count >= tuning.minimumLanesForRecycle, !isPaused else {
      lock.unlock()
      return
    }
    var slowest: (lane: Int, rate: Double, download: ActiveBlockDownload)? = nil
    for candidate in rates
    where now.timeIntervalSince(candidate.download.startDate) >= tuning.slowBlockMinimumAge {
      if let lastRecycle = lanes[candidate.lane].lastRecycle,
        now.timeIntervalSince(lastRecycle) < tuning.laneRecycleInterval
      {
        continue
      }
      let others = rates.filter { $0.lane != candidate.lane }.map(\.rate).sorted()
      let middle = others.count / 2
      let median =
        others.count % 2 == 1 ? others[middle] : (others[middle - 1] + others[middle]) / 2
      guard median > 0, candidate.rate < median * tuning.slowLaneRatio else { continue }
      if slowest.map({ candidate.rate < $0.rate }) ?? true {
        slowest = candidate
      }
    }
    guard let slowest else {
      lock.unlock()
      return
    }
    let lane = lanes[slowest.lane]
    releaseLocked(slowest.download)
    let oldSession = lane.session
    lane.session = nil
    lane.lastRecycle = now
    lock.unlock()
    statistics?.update { $0.laneRecycles += 1 }

    slowest.download.task.cancel()
    oldSession?.invalidateAndCancel()
    scheduleMoreTasks()
  }

  fileprivate func completeDownload() {
    do {
      if let sha256 {
        let digest = try sha256Hex(forFileAt: partUrl)
        guard digest == sha256 else {
          try? FileManager.default.removeItem(at: partUrl)
          try? FileManager.default.removeItem(at: manifestUrl)
          fail(ResumableDownloader.DownloadError.fileMismatch)
          return
        }
      }
      try? FileManager.default.removeItem(at: localUrl)
      try FileManager.default.moveItem(at: partUrl, to: localUrl)
      try? FileManager.default.removeItem(at: manifestUrl)
      excludeFromBackup(localUrl)
      let totalBytes = fileSize(at: localUrl)
      lock.lock()
      guard !didFinish else {
        lock.unlock()
        return
      }
      didFinish = true
      isScheduling = false
      file = nil
      let teardown = teardownLocked()
      lock.unlock()
      for session in teardown.sessions {
        session.finishTasksAndInvalidate()
      }
      handler(totalBytes, totalBytes, true, nil)
    } catch {
      fail(ResumableDownloader.DownloadError.local(error))
    }
  }

  fileprivate func fail(_ error: Error) {
    let progress: Int64
    lock.lock()
    guard !didFinish else {
      lock.unlock()
      return
    }
    didFinish = true
    isFinalizing = true
    isScheduling = false
    progress = verifiedBytes
    let teardown = teardownLocked()
    file = nil
    lock.unlock()

    for task in teardown.tasks {
      task.cancel()
    }
    for session in teardown.sessions {
      session.invalidateAndCancel()
    }
    handler(progress, probe.expectedLength, false, error)
  }
}

extension SegmentedResumableDownloaderBackend: URLSessionDataDelegate {
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    completionHandler(RedirectHeaderPolicy.redirectedRequest(request, from: response))
  }

  func urlSession(_ session: URLSession, taskIsWaitingForConnectivity task: URLSessionTask) {
    lock.lock()
    let download = isAliveLocked ? downloadLocked(for: task) : nil
    lock.unlock()

    guard let download else { return }
    requeue(download, delay: tuning.transientRetryDelay)
    task.cancel()
  }

  func urlSession(
    _ session: URLSession,
    dataTask: URLSessionDataTask,
    didReceive response: URLResponse,
    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
  ) {
    lock.lock()
    let download = isAliveLocked ? downloadLocked(for: dataTask) : nil
    lock.unlock()
    guard let download else {
      completionHandler(.cancel)
      return
    }

    guard let httpResponse = response as? HTTPURLResponse else {
      completionHandler(.cancel)
      fail(ResumableDownloader.DownloadError.unexpected)
      return
    }
    let status = httpResponse.statusCode
    if status == 206 {
      lock.lock()
      if lastThrottleDate.map({ download.startDate > $0 }) ?? true {
        backoff = 0
      }
      if download.rangeURLGeneration == rangeURLGeneration {
        rangeURLHasWorked = true
      }
      lock.unlock()
      completionHandler(.allow)
      return
    }

    completionHandler(.cancel)
    switch status {
    case 429, 503:
      lock.lock()
      throttleLocked(httpResponse, now: Date())
      lock.unlock()
      requeue(download, delay: nil)
    case _ where isTransientHTTPStatusCode(status):
      requeue(download, delay: tuning.transientRetryDelay)
    case 401, 403, 410:
      guard download.usedRedirectTarget else {
        fail(ResumableDownloader.DownloadError.server(status))
        return
      }
      handleRefusal(of: download, status: status)
    case 400...:
      fail(ResumableDownloader.DownloadError.server(status))
    default:
      fail(ResumableDownloader.DownloadError.unexpected)
    }
  }

  func urlSession(
    _ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data
  ) {
    let progress: Int64
    lock.lock()
    guard isAliveLocked, let download = downloadLocked(for: dataTask) else {
      lock.unlock()
      return
    }
    download.data.append(data)
    download.receivedBytes += Int64(data.count)
    if download.lane < lanes.count {
      lanes[download.lane].windowBytes += Int64(data.count)
    }
    guard download.receivedBytes <= Int64(download.assignment.length) else {
      lock.unlock()
      fail(ResumableDownloader.DownloadError.unexpected)
      return
    }
    progress = displayProgressLocked()
    lock.unlock()

    handler(progress, probe.expectedLength, false, nil)
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    handleCompletion(for: task, error: error)
  }
}
