import os

def convert_file(path):
    new_lines = []
    with open(path, "r") as f:
        for line in f:
            vals = list(map(float, line.strip().split()))
            cls = int(vals[0])
            pts = vals[1:]
            xs = pts[0::2]
            ys = pts[1::2]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            xc = (xmin + xmax) / 2
            yc = (ymin + ymax) / 2
            w = xmax - xmin
            h = ymax - ymin
            new_lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    with open(path, "w") as f:
        f.write("\n".join(new_lines))

def process(folder):
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith(".txt"):
                convert_file(os.path.join(root, file))

if __name__ == "__main__":
    process("dataset/train/labels")
    process("dataset/val/labels")
    process("dataset/test/labels")
    print("DONE")
