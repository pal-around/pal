{
  inputs = {
    nixpkgs.url = "nixpkgs/nixos-25.05";
    # Only for CUDA 12.9, which JAX 0.12 needs.
    nixpkgs-cuda.url = "nixpkgs/nixos-26.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, nixpkgs-cuda, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            allowUnsupportedSystem = true;
            allowBroken = true;
          };
        };
        cudaPackages = (import nixpkgs-cuda {
          inherit system;
          config.allowUnfree = true;
        }).cudaPackages_12_9;

        jax = if pkgs.stdenv.isLinux then
            pkgs.callPackage ./nix/jax.nix { inherit cudaPackages; }
          else
            (pkgs.python312.pkgs.jax.override { jaxlib = pkgs.python312.pkgs.jaxlib; }).overridePythonAttrs (_: { doCheck = false; });
        python312 = pkgs.python312.override {
          packageOverrides = final: prev: {
            jax = jax;
          };
        };

        bngen-upstream = pkgs.callPackage ./nix/bngen-upstream.nix { };
        dice = pkgs.callPackage ./nix/dice/dice.nix { };
        memo = pkgs.callPackage ./nix/memo.nix { python312 = python312; jax = jax; };
        alea-jl = pkgs.callPackage ./nix/alea.jl.nix { };
        bayestensor = pkgs.callPackage ./nix/bayestensor.nix { };

        # PAL runs from the source tree, so only its Python dependencies are listed here.
        # torch and Pyro (CPU) are the baseline's, from stock nixpkgs.
        python = python312.withPackages (ps: [
          ps.numpy
          ps.click
          ps.pytest
          memo
        ] ++ (with pkgs.python312Packages; [ torch pyro-ppl ]));
        tex = pkgs.texliveSmall.withPackages (ps: with ps; [
          latexmk
          pgfplots
          booktabs
          xcolor
          siunitx
          adjustbox
          collectbox
          multirow
          xkeyval
        ]);
        # Dice recurses deeply on large programs and overflows the default 8 MB stack;
        # this `dice` runs it with the stack limit raised as far as the system allows.
        diceUnlimitedStack = pkgs.writeShellScriptBin "dice" ''
          ulimit -s unlimited 2>/dev/null || ulimit -s "$(ulimit -H -s)"
          exec ${dice}/bin/dice "$@"
        '';
        tools = [
          python
          diceUnlimitedStack
          bngen-upstream
          alea-jl
          tex
        ] ++ (with pkgs; [
          ruff  # PAL formats the programs it prints (--print-compiled) with it
          gnumake
          coreutils
          gnugrep
          gnused
          gawk
          which
          procps
        ]);
        env = pkgs.buildEnv {
          name = "pal-artifact-env";
          paths = tools;
        };
        shellHook = ''
          unset NIX_LD NIX_LD_LIBRARY_PATH LD_LIBRARY_PATH
          export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
          export BAYESTENSOR_HOME=${bayestensor}
          export BAYESTENSOR_CLASSPATH="$(cat ${bayestensor}/classpath)"
        '';
        shell = pkgs.mkShell {
          # JDK 11 runs the BayesTensor baseline's compiler (popl/bayestensor/).
          packages = tools ++ [ pkgs.jdk11_headless ];
          # Run from the repository root: `import pal` then resolves to its source tree.
          inherit shellHook;
        };
      in
      {
        packages = pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
          default = env;
          artifact-env = env;
          inherit bayestensor;
        };
        devShells = {
          default = shell;
          artifact = shell;
        };
      }
    );
}
