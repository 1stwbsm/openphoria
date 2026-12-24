{
  description = "openphoria: an open source, euphoria-like active ragdoll runtime";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      inherit (nixpkgs) lib;
      # nixpkgs no longer supports x86_64-darwin; plain CMake still works there.
      eachSystem =
        f:
        lib.genAttrs [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ] (
          system: f nixpkgs.legacyPackages.${system}
        );

      # Only the files a package needs, so that editing docs rebuilds nothing.
      # Flakes see only files known to git: `git add` new ones.
      fs = lib.fileset;
      source =
        paths:
        fs.toSource {
          root = ./.;
          fileset = fs.unions paths;
        };
      dataFiles = [
        ./assets
        (fs.maybeMissing ./build/MODEL.BIN)
      ];
      jsFiles = [
        (fs.fileFilter (f: f.hasExt "js") ./src/gp)
        (fs.maybeMissing ./src/runtime/js)
      ];
      nativeFiles = dataFiles ++ [
        ./CMakeLists.txt
        ./cmake
        ./src
      ];

      # The native demo as one file: for this machine, or with zig for others.
      nativeDemo =
        pkgs: target: output:
        pkgs.stdenv.mkDerivation {
          pname = "openphoria-demo-${target}";
          version = "1.0.0";
          src = source (
            dataFiles
            ++ [
              ./src/gp
              ./src/runtime/native
              ./examples/native
            ]
          );
          nativeBuildInputs = lib.optional (target != "host") pkgs.zig;
          GLFW = pkgs.glfw.src;
          IMGUI = pkgs.imgui.src;
          STB = "${pkgs.stb}/include/stb";
          X11_FLAGS = map (p: "-I${lib.getDev p}/include") ([ pkgs.xorgproto ] ++ windowLibraries pkgs);
          dontConfigure = true;
          buildPhase = ''
            export ZIG_GLOBAL_CACHE_DIR=$TMPDIR/zig
            bash examples/native/build.sh ${target} $out/bin/${output}
          '';
          dontInstall = true;
          dontFixup = target != "host"; # patching would tie the file to the Nix store
          meta.license = lib.licenses.mit;
        };
      windowLibraries = pkgs: [
        pkgs.libx11
        pkgs.libxrandr
        pkgs.libxrender
        pkgs.libxinerama
        pkgs.libxcursor
        pkgs.libxi
        pkgs.libxext
        pkgs.libxfixes
      ];

      cmakePackage =
        {
          pkgs,
          stdenv ? pkgs.stdenv,
          ...
        }@args:
        stdenv.mkDerivation (
          {
            version = "1.0.0";
            src = source nativeFiles;
            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
            ];
            cmakeBuildDir = "out"; # build/ holds MODEL.BIN
            meta.license = lib.licenses.mit;
          }
          // removeAttrs args [
            "pkgs"
            "stdenv"
          ]
          // {
            cmakeFlags = [ (lib.cmakeBool "OPENPHORIA_NATIVE_ARCH" false) ] ++ args.cmakeFlags or [ ];
          }
        );

      # Builds everything and runs CTest; the result is an empty file.
      testRun =
        { pkgs, ... }@args:
        cmakePackage (
          {
            src = source (
              nativeFiles
              ++ [
                ./tests
                ./tools
              ]
            );
            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
              pkgs.nodejs
              (pkgs.python3.withPackages (p: [ p.numpy ]))
            ];
            doCheck = true;
            installPhase = "touch $out";
            dontFixup = true;
          }
          // args
        );
    in
    {
      packages = eachSystem (pkgs: rec {
        default = openphoria;

        openphoria = cmakePackage {
          inherit pkgs;
          pname = "openphoria";
          cmakeFlags = [
            (lib.cmakeBool "OPENPHORIA_TRAIN" false)
            (lib.cmakeBool "OPENPHORIA_TESTS" false)
          ];
          meta = {
            description = "Euphoria-like active ragdoll runtime";
            license = lib.licenses.mit;
          };
        };

        trainer = cmakePackage {
          inherit pkgs;
          pname = "openphoria-trainer";
          cmakeFlags = [ (lib.cmakeBool "OPENPHORIA_TESTS" false) ];
          ninjaFlags = [
            "op_train"
            "op_eval"
          ];
          installPhase = "install -Dt $out/bin op_train op_eval";
        };

        # RIGMAP.JSON and DEFAULT.GLB, regenerated
        assets =
          pkgs.runCommand "openphoria-assets"
            {
              nativeBuildInputs = [
                (pkgs.python3.withPackages (p: [ p.numpy ]))
                pkgs.blender
              ];
            }
            ''
              cp -r ${source [ ./tools ]}/tools .
              mkdir assets
              export HOME=$TMPDIR
              python3 tools/make_assets.py
              blender -b --python-exit-code 1 --python tools/make_model.py
              mv assets $out
            '';

        # Static site. It keeps the layout of the repository, which the demo's relative URLs rely on.
        web = pkgs.runCommand "openphoria-web" { } ''
          cp -r --no-preserve=mode ${
            source (dataFiles ++ jsFiles ++ [ (fs.maybeMissing ./examples/web) ])
          } $out
          echo '<!doctype html><meta http-equiv="refresh" content="0; url=examples/web/">' > $out/index.html
        '';

        # The demo as single files that need nothing installed, for x86-64 Linux and Windows
        portable = pkgs.runCommand "openphoria-portable" { } ''
          mkdir $out
          cp ${nativeDemo pkgs "linux" "openphoria-demo-linux-x86_64"}/bin/* $out
          cp ${nativeDemo pkgs "windows" "openphoria-demo-windows-x86_64.exe"}/bin/*.exe $out
          install -m 644 ${./LICENSE} $out/LICENSE.txt
          cat ${pkgs.writeText "heading" "\nThe programs contain GLFW:\n\n"} ${pkgs.glfw.src}/LICENSE.md \
            ${pkgs.writeText "heading" "\nand Dear ImGui:\n\n"} ${pkgs.imgui.src}/LICENSE.txt \
            ${pkgs.writeText "heading" "\nand stb_image by Sean Barrett and glad by David Herberth, which are in the public domain.\n"} >> $out/LICENSE.txt
        '';

        # npm tarball
        js =
          pkgs.runCommand "openphoria-js"
            {
              nativeBuildInputs = [ pkgs.nodejs ];
              src = source (
                dataFiles
                ++ jsFiles
                ++ [
                  ./package.json
                  ./LICENSE
                  (fs.maybeMissing ./README.md)
                ]
              );
            }
            ''
              export HOME=$TMPDIR
              mkdir $out
              npm pack $src --pack-destination $out
            '';
      });

      apps = eachSystem (
        pkgs:
        let
          inherit (self.packages.${pkgs.stdenv.hostPlatform.system}) trainer web;
          app = program: description: {
            type = "app";
            program = toString program;
            meta = { inherit description; };
          };
        in
        {
          train = app "${trainer}/bin/op_train" "Train the policies, in the current directory";
          eval = app "${trainer}/bin/op_eval" "Evaluate a trained MODEL.BIN";
          demo = app (pkgs.writeShellScript "openphoria-demo" ''
            exec ${lib.getExe pkgs.nodejs} ${web}/examples/web/serve.mjs "$@"
          '') "Serve the web demo";
        }
        // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          native = app (pkgs.writeShellScript "openphoria-native" ''
            export LD_LIBRARY_PATH=${
              lib.makeLibraryPath (windowLibraries pkgs ++ [ pkgs.libglvnd ])
            }''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            exec ${nativeDemo pkgs "host" "openphoria-demo"}/bin/openphoria-demo "$@"
          '') "Run the native demo";
        }
      );

      checks = eachSystem (pkgs: {
        tests = testRun {
          inherit pkgs;
          pname = "openphoria-tests";
        };

        clang = testRun {
          inherit pkgs;
          pname = "openphoria-clang";
          stdenv = pkgs.clangStdenv;
          env = lib.genAttrs [ "CFLAGS" "CXXFLAGS" ] (_: "-Wall -Wextra -Werror");
        };

        sanitizers = testRun {
          inherit pkgs;
          pname = "openphoria-sanitizers";
          cmakeBuildType = "RelWithDebInfo";
          hardeningDisable = [ "fortify" ]; # hides errors from ASan
          env = lib.genAttrs [ "CFLAGS" "CXXFLAGS" ] (
            _: "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
          );
        };

        # The native demo builds, its copy of the map and shaders is current, and split meshes have no gaps.
        native =
          pkgs.runCommand "openphoria-native-check"
            {
              nativeBuildInputs = [ pkgs.nodejs ];
              demo = lib.optionalString pkgs.stdenv.hostPlatform.isLinux (
                nativeDemo pkgs "host" "openphoria-demo"
              );
              src = source (
                jsFiles
                ++ [
                  ./examples
                  ./tests/detail.test.mjs
                  ./tools/make_native_data.mjs
                  ./package.json
                ]
              );
            }
            ''
              node $src/tools/make_native_data.mjs --check
              node $src/tests/detail.test.mjs
              touch $out
            '';

        format = pkgs.runCommand "openphoria-format" { nativeBuildInputs = [ pkgs.nixfmt ]; } ''
          nixfmt --check ${./flake.nix}
          touch $out
        '';
      });

      devShells = eachSystem (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.cmake
            pkgs.ninja
            pkgs.clang-tools
            pkgs.nodejs
            (pkgs.python3.withPackages (p: [ p.numpy ]))
          ]
          ++ lib.optional pkgs.stdenv.hostPlatform.isLinux pkgs.gdb;
          NIX_ENFORCE_NO_NATIVE = 0; # let the trainer use -march=native
        };

        assets = pkgs.mkShell { packages = [ pkgs.blender ]; }; # to look at or edit the rigs
      });

      formatter = eachSystem (pkgs: pkgs.nixfmt-tree);
    };
}
