{
  # Voice2TTS as a Nix flake: `nix build` for the package, `nix develop` for a
  # shell with every native dependency the workspace needs.
  #
  # Two packages: `voice2tts` (the default) runs on the processor, and
  # `voice2tts-cuda` also compiles CTranslate2's CUDA device code in, so the
  # card is used where the driver is present. The second needs nixpkgs'
  # unfree CUDA packages and adds a long compile; it is the same source with
  # `--features cuda`, which is what `cargo cuda` builds on every other
  # platform.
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
  #   buildInputs makes it succeed -- and because espeak-ng then does not
  #   carry sonic inside its static library, the final link needs `-lsonic`
  #   itself (RUSTFLAGS below).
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
  # # What has been run
  #
  # The processor package builds and runs. The CUDA package was written the
  # same way -- on a machine without nix -- and evaluated, not built, in CI;
  # its first `nix build` is its test. Expected first-build snags, in order:
  # a `cudaPackages` attribute name that has moved (nixpkgs renames them), and
  # nvcc rejecting the host compiler (the fix for that is already in:
  # `cudaPackages.backendStdenv`).
  description = "Voice2TTS — speak, get recognised, get re-spoken through a virtual microphone";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      # A second view of the same nixpkgs that may use NVIDIA's packages.
      # Separate so that the default package, and anyone who only ever builds
      # it, never evaluates anything unfree.
      pkgsCuda = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      inherit (pkgs) lib;

      # The Japanese dictionary the vendored crate would otherwise download.
      # The MD5 in vendor/jpreprocess-naist-jdic/prebuilt.json is checked too.
      naistJdic = pkgs.fetchurl {
        url = "https://github.com/jpreprocess/jpreprocess/releases/download/v0.15.0/naist-jdic-jpreprocess.tar.gz";
        sha256 = "8a930bbc57bf4adcf521d53544c7dc9ab8ab3aa997a591b1b1608dc5539017b8";
      };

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

      # The architectures the device code is compiled for: Turing through
      # Blackwell, the same list `xtask` uses. `ct2rs` turns 10.0 and above
      # into an explicit -gencode, which is the only way CMake's legacy
      # FindCUDA reaches a card newer than its own table.
      cudaArches = "7.5;8.0;8.6;8.9;9.0;12.0";

      # One directory shaped like the CUDA toolkit -- bin/nvcc, include/cuda.h,
      # lib/libcudart_static.a, lib/libcublas.so -- because that is what
      # `ct2rs` and CMake's FindCUDA expect CUDA_PATH to point at. nixpkgs
      # splits the toolkit into one package per component, most with several
      # outputs, so they are joined here. nvcc and cudart whole: nvcc because
      # its bin, lib and nix-support all matter, cudart because nixpkgs keeps
      # it as a single `out` on purpose (CMake wants libcudart_static.a beside
      # libcudart.so), and it is the package that holds cuda.h. Of the others
      # only the headers and the libraries the build links; the headers are
      # the `include` output -- `dev` holds only CMake and pkg-config
      # metadata. `ct2rs` accepts a root only if `include/cuda.h` is in it,
      # so a root without it is "CUDA_TOOLKIT_ROOT_DIR is not specified" with
      # the variable set. `cccl` is Thrust, which CTranslate2's device code
      # includes. cuBLAS's static library (close to a gigabyte) is deliberately
      # not here -- cuda-dynamic-loading opens the shared one by name at
      # runtime and never links it.
      cudaRoot = let
        cp = pkgsCuda.cudaPackages;
        every = p: map (o: p.${o}) p.outputs;
        # Some of the named outputs, and loudly none if a package has none of
        # them -- that is how cudart (one output) vanished from the join once.
        only = p: names: let
          have = lib.filter (o: builtins.elem o p.outputs) names;
        in if have == [ ] then
          throw "${p.pname} has none of the outputs ${toString names}; it has ${toString p.outputs}"
        else
          map (o: p.${o}) have;
      in pkgsCuda.symlinkJoin {
        name = "cuda-root-for-ct2rs";
        paths = every cp.cuda_nvcc
          ++ every cp.cuda_cudart
          ++ only cp.cccl [ "out" "dev" "include" ]
          ++ only cp.cuda_nvrtc [ "dev" "include" "lib" ]
          ++ only cp.libcublas [ "dev" "include" "lib" ]
          # cuRAND's device API is header-only (curand_kernel.h, for the
          # sampling kernels); nothing links libcurand, so only the headers.
          ++ only cp.libcurand [ "dev" "include" ];
        # The proof, at build time of this directory rather than twenty
        # minutes into CTranslate2's: each file a consumer looks for. ct2rs
        # wants cuda.h and links cudart_static; CMake's FindCUDA wants nvcc;
        # CTranslate2's device code includes cublas_v2.h, curand_kernel.h and
        # thrust (cutlass and cute it carries itself).
        postBuild = ''
          for f in include/cuda.h include/cuda_runtime.h include/cublas_v2.h \
                   include/curand_kernel.h include/thrust/version.h \
                   lib/libcudart_static.a; do
            test -e "$out/$f" || { echo "$f is not in the joined CUDA root"; exit 1; }
          done
          test -x "$out/bin/nvcc" || { echo "bin/nvcc is not in the joined CUDA root"; exit 1; }
        '';
      };

      # Opened by name at runtime -- winit's X11 and Wayland libraries, GL and
      # EGL for the renderer, xkbcommon for the keyboard, ALSA, fontconfig --
      # so the loader never sees them at link time and the closure has to
      # carry them itself, through the wrapper below.
      runtimeLibs = p: with p; [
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

      # The package, for the processor or with the card: one definition, two
      # instantiations, so the two cannot drift.
      voice2ttsWith = { p, withCuda }:
        let
          # nvcc supports a narrower range of host compilers than nixpkgs'
          # default gcc; `backendStdenv` is the one nixpkgs pairs with its
          # CUDA version, and CMake takes the stdenv's cc as nvcc's host.
          platform = if withCuda
            then p.rustPlatform.buildRustPackage.override { stdenv = p.cudaPackages.backendStdenv; }
            else p.rustPlatform.buildRustPackage;
          libs = runtimeLibs p
            # cuBLAS is opened by name when a model goes to the card, and
            # libcuda itself comes from the driver, which on NixOS lives in
            # /run/opengl-driver (autoAddDriverRunpath adds it to the rpath).
            ++ lib.optionals withCuda [ p.cudaPackages.libcublas.lib ];
        in platform {
          pname = if withCuda then "voice2tts-cuda" else "voice2tts";
          version = "0.8.0";

          # Git-tracked files only -- `git add vendor/ flake.nix` before building,
          # or the patched crate is not in the source.
          src = lib.cleanSource self;

          # No git dependencies in Cargo.lock, so the lock is the whole story and
          # no vendor hash has to be maintained by hand.
          cargoLock.lockFile = ./Cargo.lock;

          cargoBuildFlags = [ "-p" "voice2tts" ] ++ lib.optionals withCuda [ "--features" "cuda" ];

          # cmake and ninja are here for the crates that call them (ct2rs,
          # espeak-rs-sys, aec-rs-sys, onednn-src), not for this package -- but
          # nixpkgs ships each with a setup hook that takes over the configure
          # and build phases as if the package itself were a CMake project,
          # which ended in `ninja: error: loading 'build.ninja'`. The hooks are
          # switched off below; the binaries stay on PATH.
          nativeBuildInputs = with p; [
            cmake
            ninja
            pkg-config
            rustPlatform.bindgenHook # libclang, for the espeak-ng and speexdsp bindings
            makeWrapper
          ] ++ lib.optionals withCuda [
            p.cudaPackages.cuda_nvcc  # its setup hook points nvcc at backendStdenv's gcc
            p.autoAddDriverRunpath    # rpath to the driver's libcuda at runtime
          ];
          dontUseCmakeConfigure = true;
          dontUseNinjaBuild = true;
          dontUseNinjaCheck = true;
          dontUseNinjaInstall = true;

          buildInputs = with p; [
            openssl # openssl-sys is in the build graph through ort's default features
            sonic   # espeak-ng's CMake wants libsonic and sonic.h; see the header
          ] ++ libs;

          env = {
            JPREPROCESS_NAIST_JDIC_ARCHIVE = "${naistJdic}";
            ORT_SKIP_DOWNLOAD = "1";
            CARGO_NET_OFFLINE = "true";
            CMAKE_GENERATOR = "Ninja";
            CMAKE_TOOLCHAIN_FILE = "${libNotLib64}";
            # espeak-ng found nixpkgs' libsonic and so did not compile sonic
            # into its own static library -- but espeak-rs-sys's build script,
            # written for the bundled case, never tells rustc to link it.
            # `-C link-arg` lands after every object and rlib on the link
            # line, which is where a library resolving symbols from
            # libespeak-ng.a has to be.
            RUSTFLAGS = "-C link-arg=-lsonic";
          } // lib.optionalAttrs withCuda {
            # What `xtask` sets on every other platform: the toolkit root the
            # build reads (forward slashes are not a problem here) and the
            # architecture list that names Blackwell.
            CUDA_PATH = "${cudaRoot}";
            CUDA_TOOLKIT_ROOT_DIR = "${cudaRoot}";
            CUDA_ARCH_LIST = cudaArches;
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
            cp -r target/${p.stdenv.hostPlatform.rust.rustcTarget}/release/espeak-ng-data \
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
            #   --set ORT_DYLIB_PATH ${p.onnxruntime}/lib/libonnxruntime.so
            # (the app honours ORT_DYLIB_PATH first; versions should match what
            # crates/fetch/src/runtime.rs pins).
            wrapProgram $out/bin/voice2tts \
              --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath libs}
          '';

          meta = {
            description = "Speak, get recognised, optionally translated, and re-spoken through a virtual microphone"
              + lib.optionalString withCuda " (with CUDA device code compiled in)";
            homepage = "https://github.com/aldenparker/Voice2TTS";
            license = lib.licenses.gpl3Plus;
            mainProgram = "voice2tts";
            platforms = [ system ];
          };
        };

      voice2tts = voice2ttsWith { p = pkgs; withCuda = false; };
      voice2tts-cuda = voice2ttsWith { p = pkgsCuda; withCuda = true; };
    in
    {
      packages.${system} = {
        inherit voice2tts voice2tts-cuda;
        default = voice2tts;
      };

      devShells.${system}.default = pkgs.mkShell {
        inputsFrom = [ voice2tts ];
        packages = with pkgs; [ rustfmt clippy cargo-deny ];
        env = {
          JPREPROCESS_NAIST_JDIC_ARCHIVE = "${naistJdic}";
          CMAKE_TOOLCHAIN_FILE = "${libNotLib64}";
          RUSTFLAGS = "-C link-arg=-lsonic";
          LD_LIBRARY_PATH = lib.makeLibraryPath (runtimeLibs pkgs);
        };
      };
    };
}
