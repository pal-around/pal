# BayesTensor (Pan and Shaikhha, CC 2023) as released (doi:10.5281/zenodo.23407840, MIT),
# compiled with scalac together with popl/bayestensor/TimeCompile.scala, the timing runner
# that popl/bayestensor/bt_runtime.py calls. $out is BAYESTENSOR_HOME (the release's tree,
# with progs/), and $out/classpath is BAYESTENSOR_CLASSPATH.
{ lib, stdenv, fetchurl, unzip, scala_2_12, jdk11_headless }:

let
  maven = name: path: hash: fetchurl {
    url = "https://repo1.maven.org/maven2/com/lihaoyi/${path}/${name}.jar";
    inherit hash;
  };
  # The release's dependencies (build.sbt), with theirs.
  jars = [
    (maven "pprint_2.12-0.7.0" "pprint_2.12/0.7.0" "sha256-RmN7MsOiQ4M+qfEclsPJQMGr24DiAj3QhT1RleA1TUw=")
    (maven "fastparse_2.12-2.2.2" "fastparse_2.12/2.2.2" "sha256-EkHtZ/jIS7helpiqhfPEOgen4iAMgaDl8dkzLGajq0k=")
    (maven "fansi_2.12-0.3.0" "fansi_2.12/0.3.0" "sha256-tMIyAv9zew86I3LY+QeN2ZmIztScMa3x1USei4daVOM=")
    (maven "sourcecode_2.12-0.2.7" "sourcecode_2.12/0.2.7" "sha256-UqjgKxyQ3mhplKX5gYmHzsRMXflxGOS1n+JBQicJnGo=")
    (maven "geny_2.12-0.4.2" "geny_2.12/0.4.2" "sha256-MqC8cbj0ryB3+QjDA5JaQzH2/X7J2YCeobMF5FfRqjg=")
  ];
in
stdenv.mkDerivation {
  pname = "bayestensor";
  version = "1.0.0";

  src = fetchurl {
    name = "bayestensor-v1.0.0.zip";
    url = "https://zenodo.org/api/records/23407841/files/SEICS/bayestensor-v1.0.0.zip/content";
    hash = "sha256-ll1sjUFJPDSWEiuudM6Cdv+067NOWMzEZtrXziyxlE8=";
  };

  nativeBuildInputs = [ unzip scala_2_12 jdk11_headless ];

  buildPhase = ''
    runHook preBuild
    mkdir classes
    scalac -nowarn -d classes -classpath ${lib.concatStringsSep ":" jars} \
      $(find src/main/scala -name '*.scala') ${../popl/bayestensor/TimeCompile.scala}
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib
    cp -r progs LICENSE README.md $out/
    cp -r classes $out/classes
    ${lib.concatMapStringsSep "\n    " (j: "cp ${j} $out/lib/${j.name}") jars}
    echo "$out/classes:${scala_2_12}/lib/scala-library.jar:${lib.concatMapStringsSep ":" (j: "$out/lib/${j.name}") jars}" \
      > $out/classpath
    runHook postInstall
  '';

  meta = {
    description = "BayesTensor's compiler, released, with a timing runner";
    license = lib.licenses.mit;
  };
}
