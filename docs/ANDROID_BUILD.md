# VITANGI Android build

The website remains deployed through GitHub Pages. This Android pipeline creates a separate native Capacitor Android application that bundles the dashboard files locally.

## Build

The `Build VITANGI Android APK` GitHub Actions workflow runs for relevant pull requests, relevant pushes to `main`, and manual dispatches.

It:
1. Installs the exact Capacitor 6.2.1 toolchain.
2. Copies the dashboard, market-allocation script, current data snapshots, manifest and icons into `web-build`.
3. Generates and synchronizes the Android project.
4. Builds `app-debug.apk`.
5. Verifies the APK exists and uploads it as the `vitangi-android-debug-apk` artifact.

## Install and release status

The uploaded debug APK is suitable for direct Android testing after download. It is not a Play Store release and is not signed with a production release key. A production release requires a protected signing key and credentials configured by the repository owner; never commit those secrets.

The Android app bundles the latest repository data snapshots. Live refresh still depends on the dashboard's configured data workflow/provider and an internet connection. Offline launch does not mean the Sportmonks feed can refresh without connectivity.

## Verification

A successful workflow proves that the Android project compiled and that an APK artifact was produced. It does not prove installation on a physical phone, production signing, Play Store readiness, or model approval.
