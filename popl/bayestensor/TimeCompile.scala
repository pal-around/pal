package bayestensor
package driver

import java.nio.file.{Files, Paths}

// Times one exact-mode compile, after compiling an unrelated program first so the JVM has
// loaded and warmed up the compiler, and writes the generated program:
//   TimeCompile <warm-up.dice> <program.dice> <output.py>
object TimeCompile {
  def main(args: Array[String]): Unit = {
    val Array(warmup, program, output) = args
    Driver.compile(warmup, false)
    val start = System.nanoTime
    val npCode = Driver.compile(program, false)
    val seconds = (System.nanoTime - start) / 1e9
    Files.write(Paths.get(output), npCode.getBytes("UTF-8"))
    println(f"BAYESTENSOR compile: $seconds%.9f")
  }
}
