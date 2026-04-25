import sys, pickle



if (sys.argv[1]):
    filepath = sys.argv[1]
    with open(filepath, mode='rb') as f:
        data = pickle.load(f)
    print(data)
else:
    print("Please provide a file path")