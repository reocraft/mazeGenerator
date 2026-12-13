CC := nvcc
CFLAGS := -g

all: mazegenerator .extract-inputs

clean:
	rm -f mazegenerator

mazegenerator: mazegenerator.cu Makefile
	$(CC) $(CFLAGS) -o mazegenerator mazegenerator.cu

.extract-inputs:
	tar xvzf inputs.tar.gz
	touch .extract-inputs

zip:
	@echo "Generating mazegenerator.zip file to submit to Gradescope..."
	@zip -q -r mazegenerator.zip . -x .git/\* .vscode/\* .clang-format .gitignore mazegenerator inputs.tar.gz inputs/\*
	@echo "Done. Please upload mazegenerator.zip to Gradescope."

format:
	@echo "Reformatting source code."
	@clang-format -i --style=file $(wildcard *.c) $(wildcard *.h) $(wildcard *.cu)
	@echo "Done."

.PHONY: all clean zip format

