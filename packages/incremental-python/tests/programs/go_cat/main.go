// A program of Go: it opens the file named last by its own system calls, past the C library.
package main

import (
	"os"
)

func main() {
	data, err := os.ReadFile(os.Args[len(os.Args)-1])
	if err != nil {
		os.Exit(1)
	}
	os.Stdout.Write(data)
}
