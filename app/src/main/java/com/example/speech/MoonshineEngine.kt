package com.example.speech

import ai.moonshine.voice.JNI
import ai.moonshine.voice.Transcriber
import android.os.SystemClock
import com.example.performance.PerformanceTracker
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File

data class TranscriptionResult(
    val text: String,
    val confidence: Float,
    val recognitionTimeMs: Long,
    val audioProcessingTimeMs: Long
)

class MoonshineEngine(
    private val storageManager: ModelStorageManager,
    private val performanceTracker: PerformanceTracker
) {
    private val engineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val mutex = Mutex()

    private var transcriber: Transcriber? = null
    private var unloadJob: Job? = null
    private var configuredAutoUnloadSeconds: Int = 90

    private val _modelStatus = MutableStateFlow(
        if (storageManager.hasAllRequiredFiles()) ModelInstallStatus.READY_UNLOADED
        else ModelInstallStatus.NOT_INSTALLED
    )
    val modelStatus: StateFlow<ModelInstallStatus> = _modelStatus.asStateFlow()

    private val _lastError = MutableStateFlow<String?>(null)
    val lastError: StateFlow<String?> = _lastError.asStateFlow()

    fun refreshInstallState() {
        if (_modelStatus.value == ModelInstallStatus.LOADING ||
            _modelStatus.value == ModelInstallStatus.DOWNLOADING ||
            _modelStatus.value == ModelInstallStatus.VERIFYING
        ) return

        val loaded = transcriber?.isLoaded == true
        _modelStatus.value = when {
            loaded -> ModelInstallStatus.READY_LOADED
            storageManager.hasAllRequiredFiles() -> ModelInstallStatus.READY_UNLOADED
            else -> ModelInstallStatus.NOT_INSTALLED
        }
    }

    fun updateRuntimeConfig(@Suppress("UNUSED_PARAMETER") cpuThreads: Int, autoUnloadSeconds: Int) {
        configuredAutoUnloadSeconds = autoUnloadSeconds.coerceIn(30, 600)
    }

    suspend fun ensureLoaded(): Result<Unit> = mutex.withLock {
        withContext(Dispatchers.IO) {
            if (transcriber?.isLoaded == true) {
                _modelStatus.value = ModelInstallStatus.READY_LOADED
                scheduleAutoUnload()
                return@withContext Result.success(Unit)
            }

            if (!storageManager.hasAllRequiredFiles()) {
                _modelStatus.value = ModelInstallStatus.NOT_INSTALLED
                val msg = "Moonshine Tiny model is not installed. Open AI Model Manager to download or import it."
                _lastError.value = msg
                return@withContext Result.failure(IllegalStateException(msg))
            }

            _modelStatus.value = ModelInstallStatus.LOADING
            _lastError.value = null
            val startMs = SystemClock.elapsedRealtime()

            try {
                val report = storageManager.verifyInternalModel()
                if (!report.isValid) {
                    _modelStatus.value = ModelInstallStatus.ERROR
                    _lastError.value = report.summary
                    return@withContext Result.failure(IllegalStateException(report.summary))
                }

                val instance = loadWithResilientFallbacks()
                transcriber = instance
                val loadDuration = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(1L)
                performanceTracker.recordModelLoadTime(loadDuration)
                _modelStatus.value = ModelInstallStatus.READY_LOADED
                scheduleAutoUnload()
                Result.success(Unit)
            } catch (t: Throwable) {
                transcriber?.let { runCatching { it.close() } }
                transcriber = null
                _modelStatus.value = ModelInstallStatus.ERROR
                val msg = "Failed to load Moonshine Tiny: ${t.message ?: t::class.java.simpleName}"
                _lastError.value = msg
                Result.failure(IllegalStateException(msg, t))
            }
        }
    }

    private fun loadWithResilientFallbacks(): Transcriber {
        val candidateDirs = (
            listOf(storageManager.resolveActiveModelDirectory()) +
                storageManager.getCandidateDirectoriesForInference()
            ).distinctBy { it.absolutePath }

        val errors = mutableListOf<String>()

        // Stage 1: Direct file loading (zero-copy mmap via Transcriber())
        for (dir in candidateDirs) {
            if (!dir.exists() || !dir.isDirectory) continue
            val arch = detectModelArch(dir)
            val candidate = Transcriber()
            try {
                candidate.loadFromFiles(dir.absolutePath, arch)
                if (candidate.isLoaded) return candidate
                runCatching { candidate.close() }
                errors.add("files(${dir.name}): isLoaded=false")
            } catch (t: Throwable) {
                runCatching { candidate.close() }
                errors.add("files(${dir.absolutePath}): ${t.message ?: t::class.java.simpleName}")
            }
        }

        // Stage 2: In-memory loading from readable Files (bypasses FUSE/mmap issues)
        for (dir in candidateDirs) {
            val enc = File(dir, "encoder_model.ort")
            val dec = File(dir, "decoder_model_merged.ort")
            val tok = File(dir, "tokenizer.bin")
            if (!storageManager.isValidModelFile(enc, "encoder_model.ort") ||
                !storageManager.isValidModelFile(dec, "decoder_model_merged.ort") ||
                !storageManager.isValidModelFile(tok, "tokenizer.bin")
            ) {
                continue
            }
            val candidate = Transcriber()
            try {
                candidate.loadFromMemory(
                    enc.readBytes(),
                    dec.readBytes(),
                    tok.readBytes(),
                    JNI.MOONSHINE_MODEL_ARCH_TINY
                )
                if (candidate.isLoaded) return candidate
                runCatching { candidate.close() }
                errors.add("memory(${dir.name}): isLoaded=false")
            } catch (t: Throwable) {
                runCatching { candidate.close() }
                errors.add("memory(${dir.absolutePath}): ${t.message ?: t::class.java.simpleName}")
            }
        }

        // Stage 3: In-memory loading directly via MediaStore.Downloads ContentResolver URIs
        val mediaBytes = storageManager.readRequiredBytesFromMediaStore()
        if (mediaBytes != null) {
            val candidate = Transcriber()
            try {
                candidate.loadFromMemory(
                    mediaBytes.first,
                    mediaBytes.second,
                    mediaBytes.third,
                    JNI.MOONSHINE_MODEL_ARCH_TINY
                )
                if (candidate.isLoaded) return candidate
                runCatching { candidate.close() }
                errors.add("mediastore: isLoaded=false")
            } catch (t: Throwable) {
                runCatching { candidate.close() }
                errors.add("mediastore: ${t.message ?: t::class.java.simpleName}")
            }
        }

        val diagnostics = candidateDirs.joinToString(" | ") { storageManager.inspectDirectoryDiagnostics(it) }
        throw IllegalStateException(
            "${errors.joinToString("; ")} — [$diagnostics]"
        )
    }

    private fun detectModelArch(dir: File): Int {
        val isStreaming = File(dir, "streaming_config.json").exists() &&
            File(dir, "encoder.ort").exists()
        return if (isStreaming) {
            JNI.MOONSHINE_MODEL_ARCH_TINY_STREAMING
        } else {
            JNI.MOONSHINE_MODEL_ARCH_TINY
        }
    }

    suspend fun transcribeOffline(
        samples: FloatArray,
        sampleRate: Int = AudioCaptureManager.SAMPLE_RATE
    ): Result<TranscriptionResult> {
        if (samples.isEmpty()) {
            return Result.failure(IllegalArgumentException("No audio recorded. Please speak clearly after tapping."))
        }

        val audioProcStart = SystemClock.elapsedRealtime()
        val normalized = normalizeAudioGain(samples)
        val audioProcMs = (SystemClock.elapsedRealtime() - audioProcStart).coerceAtLeast(1L)
        performanceTracker.recordAudioProcessingTime(audioProcMs)

        val loadRes = ensureLoaded()
        if (loadRes.isFailure) {
            return Result.failure(loadRes.exceptionOrNull() ?: IllegalStateException("Model not loaded"))
        }

        return mutex.withLock {
            withContext(Dispatchers.IO) {
                val active = transcriber ?: return@withContext Result.failure(
                    IllegalStateException("Transcriber unavailable")
                )
                val recStart = SystemClock.elapsedRealtime()
                try {
                    val transcript = active.transcribeWithoutStreaming(normalized, sampleRate)
                    val recDuration = (SystemClock.elapsedRealtime() - recStart).coerceAtLeast(1L)
                    performanceTracker.recordRecognitionTime(recDuration)
                    scheduleAutoUnload()

                    val text = transcript?.text()?.trim().orEmpty()
                    val latencyEstimateConfidence = if (text.isBlank()) 0f else 0.90f
                    Result.success(
                        TranscriptionResult(
                            text = text,
                            confidence = latencyEstimateConfidence,
                            recognitionTimeMs = recDuration,
                            audioProcessingTimeMs = audioProcMs
                        )
                    )
                } catch (t: Throwable) {
                    val msg = "Offline transcription error: ${t.message ?: "unknown"}"
                    _lastError.value = msg
                    Result.failure(IllegalStateException(msg, t))
                }
            }
        }
    }

    suspend fun unloadModel() {
        unloadJob?.cancel()
        unloadJob = null
        mutex.withLock {
            withContext(Dispatchers.IO) {
                transcriber?.let { runCatching { it.close() } }
                transcriber = null
                refreshInstallState()
            }
        }
    }

    private fun scheduleAutoUnload() {
        unloadJob?.cancel()
        val delayMs = configuredAutoUnloadSeconds * 1000L
        unloadJob = engineScope.launch {
            delay(delayMs)
            unloadModel()
        }
    }

    private fun normalizeAudioGain(samples: FloatArray): FloatArray {
        var peak = 0f
        for (s in samples) {
            val abs = kotlin.math.abs(s)
            if (abs > peak) peak = abs
        }
        if (peak < 0.005f || peak >= 0.85f) return samples
        val gain = (0.85f / peak).coerceAtMost(6.0f)
        return FloatArray(samples.size) { i ->
            (samples[i] * gain).coerceIn(-1f, 1f)
        }
    }
}
