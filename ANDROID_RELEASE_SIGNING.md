# VITANGI Android production signing

The debug APK is not a production release. Production builds must be signed with the same persistent Android upload/release key on every release. A persistent debug keystore (including the previously saved VITANGI debug-keystore file) is still a debug identity: do not use it as the production release key or for Google Play distribution. Keep the debug and release identities separate.

## Required GitHub Actions repository secrets

Open **Repository → Settings → Secrets and variables → Actions → New repository secret** and add these exact names:

- `ANDROID_KEYSTORE_BASE64`: the existing persistent VITANGI release keystore encoded as one Base64 line.
- `ANDROID_KEYSTORE_PASSWORD`: keystore password.
- `ANDROID_KEY_ALIAS`: alias of the release key inside the keystore.
- `ANDROID_KEY_PASSWORD`: password for that key alias.

Also add this repository Actions variable under **Settings → Secrets and variables → Actions → Variables**:

- `ANDROID_SIGNING_CERT_SHA256`: the expected SHA-256 fingerprint of the original VITANGI signing certificate, copied from `keytool -list -v -keystore vitangi-release.jks` (remove colons or leave them; the workflow normalizes the value).

Do not send passwords or keystore contents in ChatGPT, commit a keystore to Git, or paste secrets into workflow logs. Store an encrypted/offline backup of the original keystore and its passwords. Do not generate a replacement key if an original Play/App signing identity already exists: Android updates must retain the same signing certificate. If no original key exists, stop and deliberately establish a new long-lived signing identity with a verified backup before the first production build.

For a Base64 value, encode the binary keystore locally without line breaks (for example, `base64 -w 0 vitangi-release.jks` on Linux). Paste that output only into the GitHub secret value field. Never paste the encoded output into source files or chat.

## Build and verify

After all four secrets are saved, open **Actions → VITANGI Signed Android Release → Run workflow**. The workflow:

1. Re-runs Python and JavaScript regression tests.
2. Bundles the existing VITANGI dashboard and data.
3. Builds the Android release variant using the persistent keystore.
4. Assigns a monotonically increasing version code to each release build so a newer APK can update an older installation.
5. Verifies the APK signature using Android `apksigner` (including v2 verification) and compares the signer certificate fingerprint against the pinned repository variable.
6. Uploads `app-release.apk` as the `vitangi-android-production-apk` artifact.

Pushing a version tag beginning with `v` also publishes the verified APK as a GitHub Release. A successful debug build does not satisfy production signing. A missing or invalid signing secret fails closed; it never falls back to an ephemeral debug key.

## Remaining external release gate

If Google Play distribution is intended, complete Play Console app ownership, package-name checks, Play App Signing enrollment and any required store listing/compliance steps separately. A signed APK can be installed directly, but a signed APK alone is not a Play Store publication.
