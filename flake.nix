{
  # Voice2TTS as a Nix flake: `nix build` for the package, `nix develop` for a
  # shell with every native dependency the workspace needs.
  #
  # # Why this builds offline at all
  #
  # The nix sandbox has no network, and three of the native crates would
  # normally reach for it. Each is handled, and each is written down here
  # because the next person to touch this file will otherwise rediscover it:
  #
  # - `jpreprocess-naist-jdic` downloads the Japanese dictionary from inside
  #   its build script. The workspace carries a patched copy (vendor/, via
  #   [patch.crates-io] in Cargo.toml) that takes the release tarball from
  #   JPREPROCESS_NAIST_JDIC_ARCHIVE instead; `naistJdic` below is that
  #   tarball, fetched by nix with a known hash.
  # - `espeak-rs-sys` builds espeak-ng, whose CMake FetchContents `sonic` from
  #   GitHub unless `find_library(sonic)` succeeds first. nixpkgs' `sonic` in
  #   buildInputs makes it succeed.
  # - `ort-sys` can download ONNX Runtime, but returns before doing so under
  #   the `load-dynamic` feature this workspace uses; ORT_SKIP_DOWNLOAD and
  #   CARGO_NET_OFFLINE are set anyway so a feature change cannot quietly
  #   reintroduce it. The runtime itself is fetched by the app on first run.
  #
  # Everything else -- CTranslate2 and its third_party, oneDNN, speexdsp,
  # sentencepiece -- is vendored inside its crate and compiles from source.
  #
  # # Toolchain
  #
  # nixpkgs-unstable's rustPlatform: its rustc is at or past the workspace's
  # `rust-version`, and one input is simpler than two. To pin exactly, add
  # `oxalica/rust-overlay` and `rust-bin.stable."1.97.0".default` -- but do not
  # use `fromRustupToolchainFile`: rust-toolchain.toml lists the Windows MSVC
  # target, and fetching that standard library is a network operation the
  # sandbox refuses.
  #
  # # flake.lock is committed
  #
  # `nix build github:aldenparker/Voice2TTS` cannot write a lock file into a
  # remote flake, so without a committed flake.lock it stops with "cannot write
  # modified lock file". After changing inputs: `nix flake lock`, commit the
  # result. nix.yml fails if the lock is missing or stale.
  #
  # # What nobody has run yet
  #
  # This file was written on a machine without nix and evaluated, not built,
  # in CI (.github/workflows/nix.yml). The first `nix build` is the test.
  # Expected first-build snags, in order of likelihood: nixpkgs' `sonic` not
  # installing `sonic.h` (fix: the overrideAttrs in the comment beside it),
  # and a cargo vendoring complaint about the [patch] path crate.
  description = "Voice2TTS — speak, get recognised, get re-spoken through a virtual microphone";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;

      # The Japanese dictionary the vendored crate would otherwise download.
      # The MD5 in vendor/jpreprocess-naist-jdic/prebuilt.json is checked too.
      naistJdic = pkgs.fetchurl {
        url = "https://github.com/jpreprocess/jpreprocess/releases/download/v0.15.0/naist-jdic-jpreprocess.tar.gz";
        sha256 = "8a930bbc57bf4adcf521d53544c7dc9ab8ab3aa997a591b1b1608dc5539017b8";
      };

      # espeak-ng's CMake wants both libsonic and sonic.h. If nixpkgs' package
      # turns out to install only the library, this is the fix:
      #   sonic = pkgs.sonic.overrideAttrs (old: {
      #     postInstall = (old.postInstall or "") + ''
      #       install -Dm644 sonic.h $out/include/sonic.h
      #     '';
      #   });
      sonic = pkgs.sonic;

      # CMake's GNUInstallDirs installs to lib64 on a 64-bit system that is not
      # Debian-flavoured -- the sandbox has no /etc/debian_version -- and
      # onednn-src, espeak-rs-sys and ct2rs all hard-code `<out>/lib` when
      # they tell rustc where to look ("could not find native static library
      # `dnnl`"). The `cmake` crate passes a CMAKE_TOOLCHAIN_FILE from the
      # environment to every build it drives, and a toolchain file is read
      # before project(), so this one line reaches all of them. It sets
      # nothing else, so CMake does not take it for cross-compiling.
      libNotLib64 = pkgs.writeText "lib-not-lib64.cmake" ''
        set(CMAKE_INSTALL_LIBDIR lib CACHE PATH "onednn-src and friends look in lib, not lib64" FORCE)
      '';

      # Opened by name at runtime -- winit's X11 and Wayland libraries, GL and
      # EGL for the renderer, xkbcommon for the keyboard, ALSA, fontconfig --
      # so the loader never sees them at link time and the closure has to
      # carry them itself, through the wrapper below.
      runtimeLibs = with pkgs; [
        libglvnd
        libxkbcommon
        wayland
        alsa-lib
        fontconfig
        freetype
        libx11
        libxcursor
        libxi
        libxrandr
        libxcb
      ];

      voice2tts = pkgs.rustPlatform.buildRustPackage {
        pname = "voice2tts";
        version = "0.8.0";

        # Git-tracked files only -- `git add vendor/ flake.nix` before building,
        # or the patched crate is not in the source.
        src = lib.cleanSource self;

        # No git dependencies in Cargo.lock, so the lock is the whole story and
        # no vendor hash has to be maintained by hand.
        cargoLock.lockFile = ./Cargo.lock;

        cargoBuildFlags = [ "-p" "voice2tts" ];

        # cmake and ninja are here for the crates that call them (ct2rs,
        # espeak-rs-sys, aec-rs-sys, onednn-src), not for this package -- but
        # nixpkgs ships each with a setup hook that takes over the configure
        # and build phases as if the package itself were a CMake project,
        # which ended in `ninja: error: loading 'build.ninja'`. The hooks are
        # switched off below; the binaries stay on PATH.
        nativeBuildInputs = with pkgs; [
          cmake
          ninja
          pkg-config
          rustPlatform.bindgenHook # libclang, for the espeak-ng and speexdsp bindings
          makeWrapper
        ];
        dontUseCmakeConfigure = true;
        dontUseNinjaBuild = true;
        dontUseNinjaCheck = true;
        dontUseNinjaInstall = true;

        buildInputs = with pkgs; [
          openssl # openssl-sys is in the build graph through ort's default features
          sonic
        ] ++ runtimeLibs;

        env = {
          JPREPROCESS_NAIST_JDIC_ARCHIVE = "${naistJdic}";
          ORT_SKIP_DOWNLOAD = "1";
          CARGO_NET_OFFLINE = "true";
          CMAKE_GENERATOR = "Ninja";
          CMAKE_TOOLCHAIN_FILE = "${libNotLib64}";
          # espeak-ng found nixpkgs' libsonic (the point of having it in
          # buildInputs) and so did not compile sonic into its own static
          # library -- but espeak-rs-sys's build script, written for the
          # bundled case, never tells rustc to link it. `-C link-arg` lands
          # after every object and rlib on the link line, which is where a
          # library resolving symbols from libespeak-ng.a has to be.
          RUSTFLAGS = "-C link-arg=-lsonic";
        };

        # The workspace's tests want espeak's data beside the test binaries
        # and, for the hardware-facing crates, a sound device; run them with
        # `cargo test --workspace` in the devShell instead.
        doCheck = false;

        # buildRustPackage builds with `--target`, so the profile directory
        # carries the triple. crates/models/build.rs staged espeak-ng-data
        # beside the binary there; it goes to share/voice2tts, which is where
        # models::espeak looks relative to bin/.
        postInstall = ''
          mkdir -p $out/share/voice2tts
          cp -r target/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/release/espeak-ng-data \
            $out/share/voice2tts/
          test -f $out/share/voice2tts/espeak-ng-data/phontab
          test -d $out/share/voice2tts/espeak-ng-data/lang
          install -Dm644 packaging/linux/voice2tts.desktop \
            $out/share/applications/voice2tts.desktop
          install -Dm644 crates/ui/ui/art/tray.png \
            $out/share/icons/hicolor/64x64/apps/voice2tts.png
          install -Dm644 LICENSE.txt $out/share/licenses/voice2tts/LICENSE.txt
          install -Dm644 COPYING $out/share/licenses/voice2tts/COPYING
          # ONNX Runtime is fetched by the app on first run into its data
          # directory. To use nixpkgs' copy instead, add to the wrapper:
          #   --set ORT_DYLIB_PATH ${pkgs.onnxruntime}/lib/libonnxruntime.so
          # (the app honours ORT_DYLIB_PATH first; versions should match what
          # crates/fetch/src/runtime.rs pins).
          wrapProgram $out/bin/voice2tts \
            --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runtimeLibs}
        '';

        meta = {
          description = "Speak, get recognised, optionally translated, and re-spoken through a virtual microphone";
          homepage = "https://github.com/aldenparker/Voice2TTS";
          license = lib.licenses.gpl3Plus;
          mainProgram = "voice2tts";
          platforms = [ system ];
        };
      };
    in
    {
      packages.${system} = {
        inherit voice2tts;
        default = voice2tts;
      };

      devShells.${system}.default = pkgs.mkShell {
        inputsFrom = [ voice2tts ];
        packages = with pkgs; [ rustfmt clippy cargo-deny ];
        env = {
          JPREPROCESS_NAIST_JDIC_ARCHIVE = "${naistJdic}";
          CMAKE_TOOLCHAIN_FILE = "${libNotLib64}";
          RUSTFLAGS = "-C link-arg=-lsonic";
          LD_LIBRARY_PATH = lib.makeLibraryPath runtimeLibs;
        };
      };
    };
}
