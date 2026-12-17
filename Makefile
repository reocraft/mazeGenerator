CC := nvcc
CFLAGS := -g

all: mazegenerator.cu Makefile
	$(CC) $(CFLAGS) -o mazegenerator mazegenerator.cu

clean:
	rm -f mazegenerator

.PHONY: all clean

