# convert HAR X_train.txt to proper CSV
input_file = "X_test.txt"
output_file = "X_test_clean.csv"

with open(input_file) as fin, open(output_file, "w") as fout:
    for line in fin:
        # split by any whitespace, join with comma
        line = ','.join(line.strip().split())
        fout.write(line + "\n")