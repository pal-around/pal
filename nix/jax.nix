# JAX 0.12.1 with its CUDA 12 plugin, for the Python of the main nixpkgs. The CUDA libraries
# come from `cudaPackages` (CUDA 12.9 from a newer nixpkgs): JAX 0.12 needs cuDNN 9.10 or later
# and NVSHMEM, and compiling for Blackwell GPUs needs ptxas from CUDA 12.8 or later. NCCL and
# NVSHMEM are NVIDIA's wheels for pip, which `pip install jax[cuda12]` also installs.
{ lib
, stdenv
, addDriverRunpath
, autoPatchelfHook
, unzip
, fetchurl
, fetchPypi
, fetchFromGitHub
, python312
, cudaPackages
}:
let
  ps = python312.pkgs;
  version = "0.12.1";
  platform = "manylinux_2_27_x86_64";

  jaxlib = ps.jaxlib-bin.overridePythonAttrs (_: {
    inherit version;
    src = fetchPypi {
      pname = "jaxlib";
      inherit version platform;
      format = "wheel";
      dist = "cp312";
      python = "cp312";
      abi = "cp312";
      hash = "sha256-WWqKd3KqkuMsLECWdXfD/+oAZFVE4hZqVPUCCLQAP0I=";
    };
  });

  # The shared libraries in an NVIDIA wheel, in $out/lib. Libraries that a library opens only for
  # some features (MPI, UCX, the driver) are left to be found at run time.
  nvidiaWheel = { pname, version, url, hash }: stdenv.mkDerivation {
    inherit pname version;
    src = fetchurl { inherit url hash; };
    dontUnpack = true;
    nativeBuildInputs = [ unzip autoPatchelfHook ];
    buildInputs = [ stdenv.cc.cc.lib ];
    autoPatchelfIgnoreMissingDeps = true;
    installPhase = ''
      unzip -q $src 'nvidia/*/lib/*' -d wheel
      mkdir -p $out/lib
      cp -r wheel/nvidia/*/lib/. $out/lib/
    '';
  };
  nccl = nvidiaWheel {
    pname = "nvidia-nccl-cu12";
    version = "2.32.7";
    url = "https://files.pythonhosted.org/packages/58/d8/717f6afe377420836199ca3cdb4c22d84ad7fa3ee57753af13a8b1afbb70/nvidia_nccl_cu12-2.32.7-py3-none-manylinux_2_27_x86_64.whl";
    hash = "sha256-vVr+06uX2iTPp5hqvwYfhMtlH1B9a0arEqBRj0XPWks=";
  };
  nvshmem = nvidiaWheel {
    pname = "nvidia-nvshmem-cu12";
    version = "3.8.0";
    url = "https://files.pythonhosted.org/packages/42/1d/3ffe6972761c9e77d6bf3cc15d0cea27ac23341de5436e091c6c965c3886/nvidia_nvshmem_cu12-3.8.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl";
    hash = "sha256-suV2DWFYrv57t0NI1RKLsbRqfdH9S3seb+VbSweIj3A=";
  };
  cuda = cudaPackages // { inherit nccl; libnvshmem = nvshmem; };

  # The libraries the plugin opens with dlopen.
  cudaLibPath = lib.makeLibraryPath (with cuda; map lib.getLib [
    libcublas cuda_cupti cuda_cudart cudnn libcufft libcusolver libcusparse libnvjitlink cuda_nvrtc
    nccl libnvshmem
  ] ++ [ addDriverRunpath.driverLink ]);

  pjrt = (ps.jax-cuda12-pjrt.override { inherit jaxlib; cudaPackages = cuda; }).overridePythonAttrs (old: {
    src = fetchPypi {
      pname = "jax_cuda12_pjrt";
      inherit version platform;
      format = "wheel";
      dist = "py3";
      python = "py3";
      hash = "sha256-N+j4XHXf8p1WJuSjpXEk4q/bZB95ER/E5GLs9mu9E0I=";
    };
    preInstallCheck = ''
      patchelf --add-rpath "${cudaLibPath}" $out/${python312.sitePackages}/jax_plugins/xla_cuda12/xla_cuda_plugin.so
    '';
    passthru = old.passthru // { inherit cudaLibPath; };
  });

  plugin = (ps.jax-cuda12-plugin.override {
    inherit jaxlib;
    cudaPackages = cuda;
    jax-cuda12-pjrt = pjrt;
  }).overridePythonAttrs (old: {
    src = fetchPypi {
      pname = "jax_cuda12_plugin";
      inherit version platform;
      format = "wheel";
      dist = "cp312";
      python = "cp312";
      abi = "cp312";
      hash = "sha256-AJnC2zhcApaVMak7m3deWTInzGFcvPAzNRGlMw+jS5E=";
    };
    preInstallCheck = ''
      patchelf --add-rpath "${cudaLibPath}" $out/${python312.sitePackages}/jax_cuda12_plugin/*.so
    '';
  });
in
(ps.jax.override {
  inherit jaxlib;
  jax-cuda12-plugin = plugin;
  cudaSupport = true;
}).overridePythonAttrs (_: {
  inherit version;
  src = fetchFromGitHub {
    owner = "jax-ml";
    repo = "jax";
    tag = "jax-v${version}";
    hash = "sha256-4Esv3gR3xmuNoy0s7ch0eh3C8bsU/4oL9SQ4ksLHGlQ=";
  };
  doCheck = false;
})
