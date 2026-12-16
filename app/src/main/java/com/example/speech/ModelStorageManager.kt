package com.example.speech

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.provider.OpenableColumns
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest

class ModelStorageManager(private val context: Context) {

    companion object {
        const val PUBLIC_RELATIVE_PATH = "Download/ALAWNI VOICE/Models/moonshine-tiny"
        const val MODEL_FOLDER_NAME = "moonshine-tiny"
        const val ESTIMATED_MODEL_SIZE_BYTES = 43_943_830L

        val REQUIRED_MODEL_FILES = listOf(
            "encoder_model.ort",
            "decoder_model_merged.ort",
            "tokenizer.bin"
        )

        val OPTIONAL_MODEL_FILES = listOf(
            "decoder_with_attention.ort",
            "config.json",
            "manifest.json"
        )

        private val MIN_FILE_SIZES = mapOf(
            "encoder_model.ort" to 500_000L,
            "decoder_model_merged.ort" to 500_000L,
            "tokenizer.bin" to 10_000L
        )
    }

    private val json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true
    }

    fun getInternalModelDir(): File {
        return File(context.filesDir, "models/$MODEL_FOLDER_NAME").apply { mkdirs() }
    }

    fun getPublicDownloadsModelDir(): File {
        val downloads = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        return File(downloads, "ALAWNI VOICE/Models/$MODEL_FOLDER_NAME")
    }

    fun getStagingDir(): File {
        return File(context.cacheDir, "model_staging/$MODEL_FOLDER_NAME").apply { mkdirs() }
    }

    fun getDisplayStorageLocation(customTreeUri: String?): String {
        val publicDir = getPublicDownloadsModelDir()
        return when {
            !customTreeUri.isNullOrBlank() ->
                "Custom SAF Folder + Download/ALAWNI VOICE/Models/$MODEL_FOLDER_NAME"
            areAllRequiredReadableIn(publicDir) ->
                publicDir.absolutePath
            else ->
                "Internal Storage/$PUBLIC_RELATIVE_PATH"
        }
    }

    /**
     * Resolves the best directly-readable directory for native C++ `fopen()` / `mmap()`.
     * Prefers user-visible Download/ALAWNI VOICE/Models/moonshine-tiny when readable & valid,
     * and falls back to internal runtime mirror if Scoped Storage restricts direct POSIX reads.
     */
    fun resolveActiveModelDirectory(): File {
        val publicDir = getPublicDownloadsModelDir()
        if (areAllRequiredReadableIn(publicDir)) {
            return publicDir
        }
        discoverReadableDownloadDir()?.let { discovered ->
            if (discovered.absolutePath != getInternalModelDir().absolutePath) {
                copyModelFiles(discovered, getInternalModelDir())
                return discovered
            }
        }
        return getInternalModelDir()
    }

    fun getCandidateDirectoriesForInference(): List<File> {
        return listOfNotNull(
            getPublicDownloadsModelDir(),
            discoverReadableDownloadDir(),
            getInternalModelDir()
        ).distinctBy { it.absolutePath }
    }

    fun hasAllRequiredFiles(): Boolean {
        if (areAllRequiredReadableIn(getPublicDownloadsModelDir())) return true
        if (areAllRequiredReadableIn(getInternalModelDir())) return true
        if (discoverReadableDownloadDir() != null) return true
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val mediaUris = queryMediaStoreDownloadsForModelFiles()
            if (REQUIRED_MODEL_FILES.all { it in mediaUris.keys }) return true
        }
        return false
    }

    fun readManifest(): ModelManifest? {
        val publicManifest = File(getPublicDownloadsModelDir(), "manifest.json")
        val internalManifest = File(getInternalModelDir(), "manifest.json")
        val manifestFile = when {
            publicManifest.exists() && publicManifest.canRead() -> publicManifest
            internalManifest.exists() -> internalManifest
            else -> return null
        }
        return try {
            json.decodeFromString<ModelManifest>(manifestFile.readText())
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Scans standard Download locations (Download/ALAWNI VOICE/Models/moonshine-tiny,
     * Download/moonshine-tiny, Download root, and MediaStore.Downloads) for externally
     * downloaded Moonshine Tiny files and synchronizes them for inference.
     */
    suspend fun scanAndImportFromDownloads(customTreeUri: String?): Result<ModelIntegrityReport> =
        withContext(Dispatchers.IO) {
            try {
                // 1. Check direct POSIX paths in Download/
                val candidateDir = discoverReadableDownloadDir()
                if (candidateDir != null) {
                    val verify = verifyDirectory(candidateDir)
                    if (verify.isValid) {
                        val staging = getStagingDir().apply {
                            deleteRecursively()
                            mkdirs()
                        }
                        copyModelFiles(candidateDir, staging)
                        return@withContext finalizeFromStaging(staging, customTreeUri)
                    }
                }

                // 2. Check MediaStore.Downloads entries owned by our app or accessible via ContentResolver
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val foundUris = queryMediaStoreDownloadsForModelFiles()
                    if (REQUIRED_MODEL_FILES.all { it in foundUris.keys }) {
                        val staging = getStagingDir().apply {
                            deleteRecursively()
                            mkdirs()
                        }
                        for ((name, uri) in foundUris) {
                            val dst = File(staging, name)
                            context.contentResolver.openInputStream(uri)?.use { input ->
                                dst.outputStream().use { out -> input.copyTo(out) }
                            }
                        }
                        return@withContext finalizeFromStaging(staging, customTreeUri)
                    }
                }

                Result.failure(
                    IllegalStateException(
                        "No readable Moonshine Tiny files found directly in Download. " +
                            "On Android 11+, files downloaded by a browser require tapping 'From Folder' or 'Import Files' to grant access."
                    )
                )
            } catch (t: Throwable) {
                Result.failure(t)
            }
        }

    suspend fun finalizeFromStaging(
        stagingDir: File,
        customTreeUri: String?,
        knownChecksums: Map<String, String> = emptyMap()
    ): Result<ModelIntegrityReport> = withContext(Dispatchers.IO) {
        val internalDir = getInternalModelDir()
        try {
            val missing = REQUIRED_MODEL_FILES.filter { !File(stagingDir, it).exists() }
            if (missing.isNotEmpty()) {
                return@withContext Result.failure(
                    IllegalStateException("Incomplete model package. Missing: ${missing.joinToString()}")
                )
            }

            // Verify staged files before replacing active internal model
            val preCheck = verifyDirectory(stagingDir, knownChecksums)
            if (!preCheck.isValid) {
                return@withContext Result.failure(IllegalStateException(preCheck.summary))
            }

            // Clean stale files in internal directory before copying fresh verified files
            internalDir.mkdirs()
            (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES).forEach { name ->
                File(internalDir, name).takeIf { it.exists() }?.delete()
            }
            copyModelFiles(stagingDir, internalDir)

            // Write config.json if absent
            writeDefaultConfigIfMissing(internalDir)

            // Build & write manifest.json
            val entries = (REQUIRED_MODEL_FILES + listOf("decoder_with_attention.ort"))
                .mapNotNull { fileName ->
                    val f = File(internalDir, fileName)
                    if (!f.exists()) null
                    else ModelFileEntry(
                        name = fileName,
                        sizeBytes = f.length(),
                        sha256 = sha256OfFile(f),
                        required = fileName in REQUIRED_MODEL_FILES
                    )
                }
            val manifest = ModelManifest(
                files = entries,
                installedAtEpochMs = System.currentTimeMillis()
            )
            File(internalDir, "manifest.json").writeText(json.encodeToString(manifest))

            // Save directly into Download/ALAWNI VOICE/Models/moonshine-tiny/ or custom SAF directory
            mirrorToUserVisibleStorage(internalDir, customTreeUri)

            // Clean staging
            stagingDir.deleteRecursively()

            Result.success(verifyInternalModel())
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    suspend fun importFromDocumentUris(
        uris: List<Uri>,
        customTreeUri: String?
    ): Result<ModelIntegrityReport> = withContext(Dispatchers.IO) {
        if (uris.isEmpty()) {
            return@withContext Result.failure(IllegalArgumentException("No files selected."))
        }
        val staging = getStagingDir().apply {
            deleteRecursively()
            mkdirs()
        }
        val allowedNames = (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES).toSet()
        try {
            uris.forEach { uri ->
                val fileName = resolveDisplayName(uri)
                    ?: return@withContext Result.failure(IllegalArgumentException("Unable to read filename for $uri"))
                val safeName = fileName.substringAfterLast('/')
                if (safeName in allowedNames) {
                    val outFile = File(staging, safeName)
                    context.contentResolver.openInputStream(uri)?.use { input ->
                        outFile.outputStream().use { output -> input.copyTo(output) }
                    } ?: return@withContext Result.failure(IllegalStateException("Cannot open $safeName"))
                }
            }
            finalizeFromStaging(staging, customTreeUri)
        } catch (t: Throwable) {
            staging.deleteRecursively()
            Result.failure(t)
        }
    }

    suspend fun importFromTreeUri(
        treeUri: Uri,
        customTreeUri: String?
    ): Result<ModelIntegrityReport> = withContext(Dispatchers.IO) {
        val staging = getStagingDir().apply {
            deleteRecursively()
            mkdirs()
        }
        val allowedNames = (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES).toSet()
        try {
            val docId = DocumentsContract.getTreeDocumentId(treeUri)
            val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, docId)
            val projection = arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME
            )
            context.contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
                val idIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                while (cursor.moveToNext()) {
                    val childId = cursor.getString(idIdx)
                    val displayName = cursor.getString(nameIdx) ?: continue
                    if (displayName in allowedNames) {
                        val fileUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, childId)
                        val outFile = File(staging, displayName)
                        context.contentResolver.openInputStream(fileUri)?.use { input ->
                            outFile.outputStream().use { output -> input.copyTo(output) }
                        }
                    }
                }
            }
            finalizeFromStaging(staging, customTreeUri)
        } catch (t: Throwable) {
            staging.deleteRecursively()
            Result.failure(t)
        }
    }

    suspend fun verifyInternalModel(): ModelIntegrityReport = withContext(Dispatchers.IO) {
        var dir = resolveActiveModelDirectory()
        val internalDir = getInternalModelDir()
        // If files are only accessible via MediaStore.Downloads URIs, hydrate internalDir first
        if (!areAllRequiredReadableIn(dir) && !areAllRequiredReadableIn(internalDir)) {
            syncMediaStoreToInternalIfPossible()
            dir = resolveActiveModelDirectory()
        }
        // Keep internal mirror synced when active dir is Download/
        if (dir.absolutePath != internalDir.absolutePath && areAllRequiredReadableIn(dir)) {
            copyModelFiles(dir, internalDir)
        }
        val manifest = readManifest()
        val expectedChecksums = manifest?.files?.associate { it.name to it.sha256 } ?: emptyMap()
        verifyDirectory(dir, expectedChecksums)
    }

    fun verifyDirectory(
        dir: File,
        expectedChecksums: Map<String, String> = emptyMap()
    ): ModelIntegrityReport {
        val checked = mutableListOf<String>()
        val missing = mutableListOf<String>()
        val corrupt = mutableListOf<String>()
        var totalSize = 0L

        for (fileName in REQUIRED_MODEL_FILES) {
            val file = File(dir, fileName)
            if (!file.exists()) {
                missing.add(fileName)
                continue
            }
            checked.add(fileName)
            val len = file.length()
            totalSize += len
            val minLen = MIN_FILE_SIZES[fileName] ?: 1L
            if (len < minLen) {
                corrupt.add("$fileName (size $len bytes < minimum $minLen bytes)")
                continue
            }
            if (!isValidModelFile(file, fileName)) {
                val hint = if (fileName.endsWith(".ort")) {
                    "invalid ORT binary (${describeFileHeader(file)}); expected ORTM header"
                } else {
                    "invalid binary (${describeFileHeader(file)})"
                }
                corrupt.add("$fileName ($hint)")
                continue
            }
            val expectedHash = expectedChecksums[fileName]
            if (!expectedHash.isNullOrBlank()) {
                val actualHash = sha256OfFile(file)
                if (!actualHash.equals(expectedHash, ignoreCase = true)) {
                    corrupt.add("$fileName (SHA-256 mismatch)")
                }
            }
        }

        val manifest = File(dir, "manifest.json")
        if (manifest.exists()) {
            checked.add("manifest.json")
            totalSize += manifest.length()
        }

        val isValid = missing.isEmpty() && corrupt.isEmpty()
        val runtimeCompat = isValid
        val summary = when {
            missing.isNotEmpty() -> "Missing required files: ${missing.joinToString()}"
            corrupt.isNotEmpty() -> "Corrupt or incompatible files: ${corrupt.joinToString()}"
            else -> "Verified ${checked.size} files (${String.format("%.1f", totalSize / (1024.0 * 1024.0))} MB) at ${dir.absolutePath}. Compatible with Moonshine Tiny."
        }
        return ModelIntegrityReport(
            isValid = isValid,
            runtimeCompatible = runtimeCompat,
            totalSizeBytes = totalSize,
            checkedFiles = checked,
            missingFiles = missing,
            corruptFiles = corrupt,
            summary = summary
        )
    }

    suspend fun deleteModel(): Boolean = withContext(Dispatchers.IO) {
        val internalDeleted = getInternalModelDir().deleteRecursively()
        getInternalModelDir().mkdirs()
        runCatching { getPublicDownloadsModelDir().deleteRecursively() }
        deleteMediaStoreCopies()
        internalDeleted
    }

    fun sha256OfFile(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buf = ByteArray(8192)
            while (true) {
                val read = input.read(buf)
                if (read <= 0) break
                digest.update(buf, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun areAllRequiredReadableIn(dir: File): Boolean {
        if (!dir.exists() || !dir.isDirectory) return false
        return REQUIRED_MODEL_FILES.all { name ->
            val file = File(dir, name)
            file.exists() && file.canRead() && isValidModelFile(file, name)
        }
    }

    private fun discoverReadableDownloadDir(): File? {
        val downloadsRoot = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        val candidates = listOf(
            File(downloadsRoot, "ALAWNI VOICE/Models/$MODEL_FOLDER_NAME"),
            File(downloadsRoot, MODEL_FOLDER_NAME),
            downloadsRoot
        )
        return candidates.firstOrNull { areAllRequiredReadableIn(it) }
    }

    fun queryMediaStoreDownloadsForModelFiles(): Map<String, Uri> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return emptyMap()
        val result = mutableMapOf<String, Uri>()
        val targetNames = (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES).toSet()
        val projection = arrayOf(
            MediaStore.Downloads._ID,
            MediaStore.Downloads.DISPLAY_NAME
        )
        try {
            context.contentResolver.query(
                MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                projection,
                null,
                null,
                "${MediaStore.Downloads.DATE_MODIFIED} DESC"
            )?.use { cursor ->
                val idIdx = cursor.getColumnIndexOrThrow(MediaStore.Downloads._ID)
                val nameIdx = cursor.getColumnIndexOrThrow(MediaStore.Downloads.DISPLAY_NAME)
                while (cursor.moveToNext()) {
                    val name = cursor.getString(nameIdx) ?: continue
                    if (name in targetNames && name !in result) {
                        val id = cursor.getLong(idIdx)
                        val uri = Uri.withAppendedPath(MediaStore.Downloads.EXTERNAL_CONTENT_URI, id.toString())
                        result[name] = uri
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return result
    }

    fun readRequiredBytesFromMediaStore(): Triple<ByteArray, ByteArray, ByteArray>? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return null
        val uris = queryMediaStoreDownloadsForModelFiles()
        if (!REQUIRED_MODEL_FILES.all { it in uris.keys }) return null
        return try {
            val enc = context.contentResolver.openInputStream(uris.getValue("encoder_model.ort"))?.use { it.readBytes() }
                ?: return null
            val dec = context.contentResolver.openInputStream(uris.getValue("decoder_model_merged.ort"))?.use { it.readBytes() }
                ?: return null
            val tok = context.contentResolver.openInputStream(uris.getValue("tokenizer.bin"))?.use { it.readBytes() }
                ?: return null
            if (!hasOrtMagic(enc) || !hasOrtMagic(dec) || tok.size < 10_000) return null
            Triple(enc, dec, tok)
        } catch (_: Throwable) {
            null
        }
    }

    private fun syncMediaStoreToInternalIfPossible(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val uris = queryMediaStoreDownloadsForModelFiles()
        if (!REQUIRED_MODEL_FILES.all { it in uris.keys }) return false
        val internalDir = getInternalModelDir().apply { mkdirs() }
        return try {
            for ((name, uri) in uris) {
                val dst = File(internalDir, name)
                context.contentResolver.openInputStream(uri)?.use { input ->
                    dst.outputStream().use { out -> input.copyTo(out) }
                }
            }
            areAllRequiredReadableIn(internalDir)
        } catch (_: Throwable) {
            false
        }
    }

    fun inspectDirectoryDiagnostics(dir: File): String {
        if (!dir.exists()) return "${dir.absolutePath}: [directory does not exist]"
        val details = (REQUIRED_MODEL_FILES + listOf("decoder_with_attention.ort")).mapNotNull { name ->
            val f = File(dir, name)
            if (!f.exists()) {
                if (name in REQUIRED_MODEL_FILES) "$name=MISSING" else null
            } else {
                "$name=${f.length()}B(${describeFileHeader(f)},r=${f.canRead()})"
            }
        }
        return "${dir.absolutePath}: ${details.joinToString(", ")}"
    }

    private fun copyModelFiles(sourceDir: File, destDir: File) {
        destDir.mkdirs()
        val allAllowed = (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES).toSet()
        sourceDir.listFiles()?.forEach { src ->
            if (src.isFile && src.name in allAllowed && src.canRead()) {
                val dst = File(destDir, src.name)
                if (src.absolutePath != dst.absolutePath) {
                    src.copyTo(dst, overwrite = true)
                }
            }
        }
    }

    fun isValidModelFile(file: File, expectedName: String = file.name): Boolean {
        if (!file.exists() || !file.isFile || !file.canRead()) return false
        val minLen = MIN_FILE_SIZES[expectedName] ?: 1L
        if (file.length() < minLen) return false
        return try {
            FileInputStream(file).use { input ->
                val header = ByteArray(16)
                val read = input.read(header)
                if (read < 8) return false
                val textPrefix = String(header, 0, minOf(read, 12), Charsets.UTF_8).trimStart()
                if (textPrefix.startsWith("<") || textPrefix.startsWith("{") || textPrefix.startsWith("PK")) {
                    return false
                }
                if (expectedName.endsWith(".ort")) {
                    hasOrtMagic(header, read)
                } else {
                    true
                }
            }
        } catch (_: Throwable) {
            false
        }
    }

    private fun hasOrtMagic(bytes: ByteArray, length: Int = bytes.size): Boolean {
        if (length < 8) return false
        return bytes[4] == 'O'.code.toByte() &&
            bytes[5] == 'R'.code.toByte() &&
            bytes[6] == 'T'.code.toByte() &&
            bytes[7] == 'M'.code.toByte()
    }

    private fun describeFileHeader(file: File): String {
        if (!file.exists()) return "MISSING"
        if (!file.canRead()) return "UNREADABLE"
        return try {
            FileInputStream(file).use { input ->
                val header = ByteArray(12)
                val read = input.read(header)
                if (read < 8) return "TOO_SHORT($read)"
                val textPrefix = String(header, 0, read, Charsets.UTF_8).trimStart()
                when {
                    hasOrtMagic(header, read) -> "ORTM"
                    textPrefix.startsWith("<") -> "HTML/XML"
                    textPrefix.startsWith("{") -> "JSON"
                    textPrefix.startsWith("PK") -> "ZIP"
                    else -> "HEX:" + header.take(8).joinToString("") { "%02x".format(it) }
                }
            }
        } catch (t: Throwable) {
            "ERR:${t.javaClass.simpleName}"
        }
    }

    private fun writeDefaultConfigIfMissing(dir: File) {
        val cfg = File(dir, "config.json")
        if (!cfg.exists()) {
            cfg.writeText(
                """
                {
                  "model_type": "moonshine",
                  "variant": "tiny-en",
                  "sample_rate": 16000,
                  "quantized": true
                }
                """.trimIndent()
            )
        }
    }

    private fun mirrorToUserVisibleStorage(sourceDir: File, customTreeUri: String?) {
        val allFiles = (REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES)
            .map { File(sourceDir, it) }
            .filter { it.exists() }

        if (!customTreeUri.isNullOrBlank()) {
            if (writeFilesToSafTree(Uri.parse(customTreeUri), allFiles)) return
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            deleteMediaStoreCopies()
            val publicDir = getPublicDownloadsModelDir()
            allFiles.forEach { srcFile ->
                runCatching {
                    val existing = File(publicDir, srcFile.name)
                    if (existing.exists() && existing.canWrite()) {
                        existing.delete()
                    }
                }
                var wroteViaMediaStore = false
                try {
                    val mime = if (srcFile.name.endsWith(".json")) "application/json" else "application/octet-stream"
                    val values = ContentValues().apply {
                        put(MediaStore.Downloads.DISPLAY_NAME, srcFile.name)
                        put(MediaStore.Downloads.RELATIVE_PATH, "$PUBLIC_RELATIVE_PATH/")
                        put(MediaStore.Downloads.MIME_TYPE, mime)
                        put(MediaStore.Downloads.IS_PENDING, 1)
                    }
                    val resolver = context.contentResolver
                    val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                    if (uri != null) {
                        resolver.openOutputStream(uri)?.use { out ->
                            srcFile.inputStream().use { input -> input.copyTo(out) }
                        }
                        values.clear()
                        values.put(MediaStore.Downloads.IS_PENDING, 0)
                        resolver.update(uri, values, null, null)
                        wroteViaMediaStore = true
                    }
                } catch (_: Throwable) {
                }
                if (!wroteViaMediaStore) {
                    runCatching {
                        publicDir.mkdirs()
                        val dst = File(publicDir, srcFile.name)
                        if (srcFile.absolutePath != dst.absolutePath) {
                            srcFile.copyTo(dst, overwrite = true)
                        }
                    }
                }
            }
        } else {
            val publicDir = getPublicDownloadsModelDir().apply { mkdirs() }
            copyModelFiles(sourceDir, publicDir)
        }
    }

    private fun writeFilesToSafTree(treeUri: Uri, files: List<File>): Boolean {
        return try {
            val rootDocId = DocumentsContract.getTreeDocumentId(treeUri)
            val parentDocUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, rootDocId)
            files.forEach { file ->
                val createdUri = DocumentsContract.createDocument(
                    context.contentResolver,
                    parentDocUri,
                    "application/octet-stream",
                    file.name
                )
                if (createdUri != null) {
                    context.contentResolver.openOutputStream(createdUri)?.use { out ->
                        file.inputStream().use { input -> input.copyTo(out) }
                    }
                }
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    private fun deleteMediaStoreCopies() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            try {
                context.contentResolver.delete(
                    MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                    "${MediaStore.Downloads.RELATIVE_PATH} LIKE ?",
                    arrayOf("%ALAWNI VOICE/Models/moonshine-tiny%")
                )
            } catch (_: Throwable) {
            }
        }
    }

    private fun resolveDisplayName(uri: Uri): String? {
        return try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        cursor.getString(cursor.getColumnIndexOrThrow(OpenableColumns.DISPLAY_NAME))
                    } else null
                } ?: uri.lastPathSegment
        } catch (_: Throwable) {
            uri.lastPathSegment
        }
    }
}
