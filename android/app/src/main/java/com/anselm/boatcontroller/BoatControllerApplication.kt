package com.anselm.boatcontroller

import android.Manifest
import android.app.Application
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import androidx.core.app.ActivityCompat
import com.anselm.boatcontroller.controller.BLEController
import com.anselm.boatcontroller.controller.Controller
import com.anselm.boatcontroller.controller.Controller.Companion.ARM_LENGTH
import com.anselm.boatcontroller.controller.ControllerMock
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.Locale
import kotlin.math.abs

class BoatControllerApplication: Application() {
    lateinit var controller: Controller
    lateinit var classifier: Classifier
    private lateinit var captureDirectory: File
    lateinit var prefs: BoatControllerPreferences
    val applicationScope = CoroutineScope(SupervisorJob())

    private fun initClassifier(className: String): Classifier {
        return Class.forName(className)
            .getDeclaredConstructor(Context::class.java, Function1::class.java)
            .newInstance(this, { it: Double -> steer(it) }) as Classifier
    }

    override fun onCreate() {
        super.onCreate()
        app = this
        prefs = loadPreferences()
        averager = Averager(windowSize = prefs.averagerWindow)
        controller = if ( prefs.useMockController ) ControllerMock() else BLEController()
        // Initiates the classifier.
        @Suppress("KotlinConstantConditions")
        val className = when(BuildConfig.FLAVOR) {
            "pytorch" -> "com.anselm.boatcontroller.TorchClassifier"
            "tensorflow" -> "com.anselm.boatcontroller.TensorflowClassifier"
            else -> throw NotImplementedError("${BuildConfig.FLAVOR} has no classifier class defined.")
        }
        try {
            classifier = initClassifier(className)
        } catch (e: Exception) {
            Log.e(TAG, "Unable to initiate classifier $className", e)
        }
        Log.i(TAG, "Classifier of ${classifier.javaClass::class.qualifiedName} built.")
        // Initiates images and labels capture.
        captureDirectory = File(applicationContext!!.filesDir, "capture")
        captureDirectory.mkdirs()
    }

    private fun loadPreferences(): BoatControllerPreferences {
        return BoatControllerPreferences.load(applicationContext.getSharedPreferences(
            "preferences", MODE_PRIVATE
        ))
    }

    fun updatePreferences(change: (BoatControllerPreferences) -> BoatControllerPreferences)
        : BoatControllerPreferences
    {
        val useMockController = prefs.useMockController
        val averagerWindow = prefs.averagerWindow
        prefs = change(prefs)
        prefs.save(applicationContext.getSharedPreferences("preferences", MODE_PRIVATE))
        if ( prefs.averagerWindow != averagerWindow ) {
            averager = Averager(windowSize = prefs.averagerWindow)
            resetPid()
        }
        if ( prefs.useMockController != useMockController ) {
            controller.disconnect()
            if ( prefs.useMockController ) {
                Log.i(TAG, "Switching mock controller to MokController")
                controller = ControllerMock()
            } else {
                Log.i(TAG, "Switching mock controller to BLEController")
                controller = BLEController()
            }

        }
        return prefs
    }

    fun toast(msg: String) {
        applicationScope.launch(Dispatchers.Main) {
            Toast.makeText(applicationContext, msg, Toast.LENGTH_LONG).show()
        }
    }


    val allPermissions = arrayOf(
        Manifest.permission.BLUETOOTH_SCAN,
        Manifest.permission.BLUETOOTH_CONNECT,
        Manifest.permission.BLUETOOTH_ADVERTISE,
        Manifest.permission.ACCESS_COARSE_LOCATION,
        Manifest.permission.ACCESS_FINE_LOCATION,
        Manifest.permission.CAMERA
    )

    fun checkPermissions(): Boolean {
        return allPermissions.all {
            ActivityCompat.checkSelfPermission(
                this,
                it
            ) == PackageManager.PERMISSION_GRANTED
        }
    }

    private var averager = Averager(windowSize = 2)
    private var autoPilotOn = false
    private var pidIntegral = 0.0
    private var pidPrevError = 0.0
    private var pidLastTimeMs = -1L

    private fun resetPid() {
        averager.reset()
        pidIntegral = 0.0
        pidPrevError = 0.0
        pidLastTimeMs = -1L
    }

    fun classifierEnabled(onOff: Boolean) {
        classifier.enable(onOff)
        if ( ! onOff ) {
            autoPilotEnabled(false)
        }
    }

    fun autoPilotEnabled(onOff:Boolean) {
        resetPid()
        autoPilotOn = onOff
        if (!onOff) {
            controller.stop()
        }
    }

    private fun steer(median: Double) {
        if ( ! autoPilotOn ) {
            return
        }
        val now = SystemClock.elapsedRealtime()
        val dt = if (pidLastTimeMs >= 0L) {
            ((now - pidLastTimeMs) / 1000.0).coerceAtMost(MAX_PID_DT_SEC)
        } else {
            0.0
        }
        val hasPrev = pidLastTimeMs >= 0L

        averager.append(median)
        val avgMedian = averager.average()
        val error = avgMedian - 0.5

        val ki = prefs.ki.toDouble()
        if (ki > 0.0) {
            if (dt > 0.0) {
                pidIntegral += error * dt
            }
            val maxIntegral = INTEGRAL_LIMIT / ki
            pidIntegral = pidIntegral.coerceIn(-maxIntegral, maxIntegral)
        } else {
            pidIntegral = 0.0
        }

        val derivative = if (hasPrev && dt > 0.001) {
            (error - pidPrevError) / dt
        } else {
            0.0
        }

        pidPrevError = error
        pidLastTimeMs = now

        val u = prefs.kp.toDouble() * error + ki * pidIntegral + prefs.kd.toDouble() * derivative
        var newPosition = (ARM_LENGTH.toDouble() * (0.5 + u))
            .coerceIn(0.0, ARM_LENGTH.toDouble())
            .toLong()
        if ( ! prefs.leftMount ) {
            newPosition = ARM_LENGTH - newPosition
        }
        val pidDebug = String.format(
            Locale.US,
            "median=%.3f avg=%.3f err=%.3f dt=%.2fs I=%.3f D=%.3f u=%.3f",
            median, avgMedian, error, dt, pidIntegral, derivative, u
        )
        if (abs(newPosition - controller.positionMm) / ARM_LENGTH.toDouble() > prefs.deadbandPct / 100.0) {
            Log.d(TAG, "Steering ($pidDebug), request $newPosition mm")
            controller.goto(newPosition) {
                Log.d(TAG, "Steering completed or aborted $it mm.")
            }
        } else {
            Log.d(TAG, "Steering ($pidDebug), request $newPosition mm (within scope).")
        }
    }

    fun saveBitmap(bm: Bitmap, filename: String): Boolean {
        try {
            val file = File(captureDirectory, filename)
            FileOutputStream(file).use { outputStream ->
                BufferedOutputStream(outputStream).use {
                    bm.compress(Bitmap.CompressFormat.PNG, 99, it)
                }
            }
            return true
        } catch (e: IOException) {
            Log.e(TAG, "Failed to save bitmap to $filename", e)
        }
        return false
    }

    fun deleteCapturedFiles() {
        captureDirectory.listFiles()?.forEach { file ->
            if ( file.isFile ) {
                file.delete()
            }
        }
    }

    fun listCaptureFiles() : Array<File> {
        return captureDirectory.listFiles() ?: emptyArray()
    }

    val captureFileCount: Int
        get() {
            return captureDirectory.listFiles()?.size ?: 0
        }

    companion object {
        private const val INTEGRAL_LIMIT = 0.35
        private const val MAX_PID_DT_SEC = 2.5

        lateinit var app: BoatControllerApplication
            private set
    }
}