package com.anselm.boatcontroller

import android.content.SharedPreferences
import androidx.core.content.edit

data class BoatControllerPreferences(
    var captureCount: Int,
    var analysisDelayMillis: Long,
    var alwaysOn: Boolean,
    var leftMount: Boolean,
    var useMockController: Boolean,
    var kp: Float,
    var ki: Float,
    var kd: Float,
    var deadbandPct: Float,
    var averagerWindow: Int,
) {
    fun save(prefs: SharedPreferences) {
        prefs.edit() {
            putInt("captureCount", captureCount)
            putLong("analysisDelayMillis", analysisDelayMillis)
            putBoolean("alwaysOn", alwaysOn)
            putBoolean("leftMount", leftMount)
            putBoolean("useMockController", useMockController)
            putFloat("kp", kp)
            putFloat("ki", ki)
            putFloat("kd", kd)
            putFloat("deadbandPct", deadbandPct)
            putInt("averagerWindow", averagerWindow)
        }
    }

    companion object {
        fun load(prefs: SharedPreferences) : BoatControllerPreferences{
            return BoatControllerPreferences(
                captureCount = prefs.getInt("captureCount", 5),
                analysisDelayMillis = prefs.getLong("analysisDelayMillis", 500L),
                alwaysOn = prefs.getBoolean("alwaysOn", true),
                leftMount = prefs.getBoolean("leftMount", true),
                useMockController = prefs.getBoolean("useMockController", false),
                kp = prefs.getFloat("kp", 2.8f),
                ki = prefs.getFloat("ki", 0.12f),
                kd = prefs.getFloat("kd", 1.6f),
                deadbandPct = prefs.getFloat("deadbandPct", 2.0f),
                averagerWindow = prefs.getInt("averagerWindow", 2).coerceAtLeast(1),
            )
        }
    }
}