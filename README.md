**How to run**

To compile, run the following:
make

Now, if you want to print all mazes, run the following:
./mazegenerator all

If you want to just print the first maze, run the following:
./mazegenerator

If you want to specify which maze you want to print, then run the following:
./mazegenerator n

where n is an integer between 0 inclusive and BLOCK_NUM exclusive.
If a value greater than or equal to BLOCK_NUM is given, it will wrap around.