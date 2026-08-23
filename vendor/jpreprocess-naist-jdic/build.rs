// Vendored into Voice2TTS from jpreprocess-naist-jdic 0.15.0 (BSD-3-Clause; see
// NOTICE.txt and README.md), with ONE change, marked "Voice2TTS:" below.
//
// The published crate downloads the dictionary inside this build script and
// has no way to be handed it instead -- the only escape is DOCS_RS, which
// writes stub files rather than a dictionary. That makes every offline build
// impossible: the Nix flake, a distribution's own package builder, a machine
// behind a proxy. The change: when JPREPROCESS_NAIST_JDIC_ARCHIVE names the
// release tarball on disk, it is read from there and verified against the
// same MD5 as a download would be, and nothing else differs. Without the
// variable this file is the upstream script, byte for byte in behaviour.
//
// Wired in through `[patch.crates-io]` in the workspace Cargo.toml, so every
// build -- not only the offline ones -- goes through this copy, and the
// package.yml workflow builds with the variable set so the offline path is
// exercised on every push rather than on the day somebody needs it.
use std::error::Error;

#[cfg(feature = "naist-jdic")]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=prebuilt.json");
    println!("cargo:rerun-if-changed=build.json");
    // Voice2TTS: the offline switch is part of what this script depends on.
    println!("cargo:rerun-if-env-changed=JPREPROCESS_NAIST_JDIC_ARCHIVE");

    fetch_dictionary::download(false).await
}

#[cfg(not(feature = "naist-jdic"))]
fn main() -> Result<(), Box<dyn Error>> {
    Ok(())
}

#[cfg(feature = "naist-jdic")]
mod fetch_dictionary {
    use serde::{Deserialize, Serialize};
    use std::{
        error::Error,
        path::{Path, PathBuf},
    };

    pub async fn download(force_build: bool) -> Result<(), Box<dyn Error>> {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let work_dir = out_dir.join("work");
        let dict_dir = out_dir.join("naist-jdic");

        println!(
            "cargo::rustc-env=JPREPROCESS_WORKDIR={}",
            dict_dir.display()
        );

        if std::env::var("DOCS_RS").is_ok() {
            // Skip building the dictionary when building docs.rs
            std::fs::create_dir_all(&dict_dir)?;
            const FILE_NAMES: &[&str] = &[
                "metadata.json",
                "char_def.bin",
                "matrix.mtx",
                "dict.da",
                "dict.vals",
                "unk.bin",
                "dict.wordsidx",
                "dict.words",
            ];
            for file_name in FILE_NAMES {
                std::fs::write(dict_dir.join(file_name), b"{}")?;
            }
            return Ok(());
        }

        // Voice2TTS: an offline build hands us the prebuilt release tarball as
        // a file. It is verified against prebuilt.json's digest exactly as a
        // download is, so a wrong file fails the same way a corrupt one does,
        // and then takes the same path as a download from there on.
        if let Some(archive) = std::env::var_os("JPREPROCESS_NAIST_JDIC_ARCHIVE") {
            let archive = PathBuf::from(archive);
            println!(
                "Using the prebuilt naist-jdic from {} (JPREPROCESS_NAIST_JDIC_ARCHIVE)",
                archive.display()
            );
            let prebuilt = read_prebuilt_config()?;
            let bytes = std::fs::read(&archive).map_err(|e| {
                std::io::Error::other(format!(
                    "JPREPROCESS_NAIST_JDIC_ARCHIVE={} could not be read: {e}",
                    archive.display()
                ))
            })?;
            let prebuilt_download_dir = work_dir.join("naist-jdic-prebuilt");
            prebuilt.unpack_verified(&bytes, &prebuilt_download_dir)?;
            place_first_entry(&prebuilt_download_dir, &dict_dir)?;
            return Ok(());
        }

        let client = reqwest::ClientBuilder::new()
            .timeout(std::time::Duration::from_secs(30))
            .user_agent(concat!(
                "jpreprocess-naist-jdic/",
                env!("CARGO_PKG_VERSION"),
            ))
            .build()?;

        if !force_build {
            match download_prebuilt(&client, &work_dir, &dict_dir).await {
                Ok(_) => return Ok(()),
                Err(e) => {
                    println!(
                    "Failed to download prebuilt naist-jdic, falling back to building from source: {}",
                    e
                );
                }
            }
        }

        println!("Downloading and building naist-jdic from source...");

        let build = {
            let config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("build.json");
            let config_data = std::fs::read_to_string(config_path)?;
            serde_json::from_str::<BuildConfig>(&config_data)?
        };

        build.build(&client, &work_dir, &dict_dir).await?;

        Ok(())
    }

    /// prebuilt.json: where the release tarball is, and what it hashes to.
    fn read_prebuilt_config() -> Result<FetchConfig, Box<dyn Error>> {
        let config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("prebuilt.json");
        let config_data = std::fs::read_to_string(config_path)?;
        Ok(serde_json::from_str::<FetchConfig>(&config_data)?)
    }

    /// The tarball unpacks to one directory; that directory becomes `out_dir`.
    fn place_first_entry(unpacked_in: &Path, out_dir: &Path) -> Result<(), Box<dyn Error>> {
        let prebuilt_name = std::fs::read_dir(unpacked_in)?
            .next()
            .ok_or("No directory found in prebuilt download dir")??
            .file_name();
        let prebuilt_dir = unpacked_in.join(prebuilt_name);
        std::fs::rename(&prebuilt_dir, out_dir)?;
        Ok(())
    }

    async fn download_prebuilt(
        client: &reqwest::Client,
        work_dir: &Path,
        out_dir: &Path,
    ) -> Result<(), Box<dyn Error>> {
        let prebuilt = read_prebuilt_config()?;

        println!("Attempting to download prebuilt naist-jdic...");
        let prebuilt_download_dir = work_dir.join("naist-jdic-prebuilt");
        prebuilt.fetch(client, &prebuilt_download_dir).await?;

        println!("Successfully downloaded prebuilt naist-jdic.");

        place_first_entry(&prebuilt_download_dir, out_dir)
    }

    /// Configuration for building the dictionary from source (fallback)
    #[derive(Clone, Serialize, Deserialize)]
    struct BuildConfig {
        src: FetchConfig,
        metadata: lindera_dictionary::dictionary::metadata::Metadata,
    }

    impl BuildConfig {
        async fn build(
            &self,
            client: &reqwest::Client,
            work_dir: &Path,
            out_dir: &Path,
        ) -> Result<(), Box<dyn Error>> {
            let src_download_dir = work_dir.join("src");
            self.src.fetch(client, &src_download_dir).await?;

            let src_name = std::fs::read_dir(&src_download_dir)?
                .next()
                .ok_or("No directory found in source download dir")??
                .file_name();
            let src_dir = src_download_dir.join(src_name);

            jpreprocess_dictionary::dictionary::to_dict::JPreprocessDictionaryBuilder::new(
                self.metadata.clone(),
            )
            .build_dictionary(&src_dir, out_dir)?;

            Ok(())
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct FetchConfig {
        url: String,
        digest: String,
    }

    impl FetchConfig {
        async fn fetch(&self, client: &reqwest::Client, path: &Path) -> Result<(), Box<dyn Error>> {
            let response = client.get(&self.url).send().await?;
            let bytes = response.bytes().await?;
            self.unpack_verified(&bytes, path)
        }

        /// Voice2TTS: the verify-and-unpack half of `fetch`, split out so a
        /// tarball from disk goes through exactly the same check.
        fn unpack_verified(&self, bytes: &[u8], path: &Path) -> Result<(), Box<dyn Error>> {
            let mut context = md5::Context::new();
            context.consume(bytes);
            let digest = context.finalize();
            let hash = format!("{:x}", digest);
            if hash != self.digest {
                return Err(Box::new(std::io::Error::other(format!(
                    "MD5 hash mismatch for prebuilt dictionary: expected {}, got {}",
                    self.digest, hash
                ))));
            }

            let tar = flate2::read::GzDecoder::new(bytes);
            let mut archive = tar::Archive::new(tar);
            archive.unpack(path)?;

            Ok(())
        }
    }
}
