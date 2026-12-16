package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.speech.ModelDownloadManager
import com.example.speech.ModelStorageManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ModelStorageAndIntegrityTest {

    private fun createValidOrtBytes(size: Int = 600_000): ByteArray {
        val bytes = ByteArray(size) { 0x10 }
        bytes[0] = 0x14
        bytes[4] = 'O'.code.toByte()
        bytes[5] = 'R'.code.toByte()
        bytes[6] = 'T'.code.toByte()
        bytes[7] = 'M'.code.toByte()
        return bytes
    }

    @Test
    fun `fresh install has no bundled model and verification reports missing files`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val storage = ModelStorageManager(context)
        storage.getInternalModelDir().deleteRecursively()
        storage.getPublicDownloadsModelDir().deleteRecursively()

        assertFalse(storage.hasAllRequiredFiles())
        val report = storage.verifyDirectory(storage.getInternalModelDir())
        assertFalse(report.isValid)
        assertEquals(3, report.missingFiles.size)
    }

    @Test
    fun `integrity verification detects corrupt html download masquerading as ort`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val storage = ModelStorageManager(context)
        val tempDir = File(context.cacheDir, "test_corrupt_model").apply {
            deleteRecursively()
            mkdirs()
        }

        File(tempDir, "encoder_model.ort").writeBytes(("<html>404</html>" + "x".repeat(600_000)).toByteArray())
        File(tempDir, "decoder_model_merged.ort").writeBytes(createValidOrtBytes())
        File(tempDir, "tokenizer.bin").writeBytes(ByteArray(20_000) { 0x11 })

        val report = storage.verifyDirectory(tempDir)
        assertFalse(report.isValid)
        assertTrue(report.corruptFiles.any { it.contains("encoder_model.ort") })
        tempDir.deleteRecursively()
    }

    @Test
    fun `integrity verification rejects non-ORTM binary such as renamed onnx file`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val storage = ModelStorageManager(context)
        val tempDir = File(context.cacheDir, "test_non_ortm_model").apply {
            deleteRecursively()
            mkdirs()
        }

        File(tempDir, "encoder_model.ort").writeBytes(ByteArray(600_000) { 0x08 })
        File(tempDir, "decoder_model_merged.ort").writeBytes(createValidOrtBytes())
        File(tempDir, "tokenizer.bin").writeBytes(ByteArray(20_000) { 0x11 })

        val report = storage.verifyDirectory(tempDir)
        assertFalse(report.isValid)
        assertTrue(report.corruptFiles.any { it.contains("expected ORTM header") })
        tempDir.deleteRecursively()
    }

    @Test
    fun `integrity verification validates binary model files and sha256 checksums`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val storage = ModelStorageManager(context)
        val tempDir = File(context.cacheDir, "test_valid_model").apply {
            deleteRecursively()
            mkdirs()
        }

        val enc = File(tempDir, "encoder_model.ort").apply { writeBytes(createValidOrtBytes()) }
        val dec = File(tempDir, "decoder_model_merged.ort").apply { writeBytes(createValidOrtBytes()) }
        val tok = File(tempDir, "tokenizer.bin").apply { writeBytes(ByteArray(25_000) { 0x54 }) }

        val checksums = mapOf(
            "encoder_model.ort" to storage.sha256OfFile(enc),
            "decoder_model_merged.ort" to storage.sha256OfFile(dec),
            "tokenizer.bin" to storage.sha256OfFile(tok)
        )

        val validReport = storage.verifyDirectory(tempDir, checksums)
        assertTrue(validReport.isValid)
        assertTrue(validReport.runtimeCompatible)

        val mismatchReport = storage.verifyDirectory(
            tempDir,
            checksums + ("tokenizer.bin" to "0000000000000000")
        )
        assertFalse(mismatchReport.isValid)
        assertTrue(mismatchReport.corruptFiles.any { it.contains("SHA-256 mismatch") })
        tempDir.deleteRecursively()
    }

    @Test
    fun `discover and resolve model placed directly in Download folder`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val storage = ModelStorageManager(context)
        storage.getInternalModelDir().deleteRecursively()
        val downloadDir = storage.getPublicDownloadsModelDir().apply {
            deleteRecursively()
            mkdirs()
        }

        File(downloadDir, "encoder_model.ort").writeBytes(createValidOrtBytes())
        File(downloadDir, "decoder_model_merged.ort").writeBytes(createValidOrtBytes())
        File(downloadDir, "tokenizer.bin").writeBytes(ByteArray(25_000) { 0x54 })

        assertTrue(storage.hasAllRequiredFiles())
        assertEquals(downloadDir.absolutePath, storage.resolveActiveModelDirectory().absolutePath)
        assertEquals(downloadDir.absolutePath, storage.getDisplayStorageLocation(null))

        downloadDir.deleteRecursively()
    }

    @Test
    fun `native manifest parser supports download_url and excludes broken urls`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val manager = ModelDownloadManager(ModelStorageManager(context))
        val sampleJson = """
            {
              "groups": [
                {
                  "base_url": "https://download.moonshine.ai/model/tiny-en/quantized/tiny-en",
                  "files": [
                    {"name": "encoder_model.ort", "download_url": "https://download.moonshine.ai/model/tiny-en/quantized/tiny-en/encoder_model.ort", "size": 13281600},
                    {"name": "decoder_model_merged.ort", "size": 30412256},
                    {"name": "tokenizer.bin", "size": 249974}
                  ]
                }
              ]
            }
        """.trimIndent()
        val parsed = manager.parseNativeDependencyManifest(sampleJson)
        assertEquals(3, parsed.size)
        assertTrue(parsed.all { it.urls.isNotEmpty() && it.urls.none { u -> u.contains("/ort/") } })
        assertEquals(
            "https://download.moonshine.ai/model/tiny-en/quantized/tiny-en/encoder_model.ort",
            parsed[0].urls.first()
        )
    }
}
