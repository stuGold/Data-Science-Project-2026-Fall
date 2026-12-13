import csv 
import glob
import os

def bin_value(value, cutoff, labels): 
    """
    Bin a numeric value into categories based on a cutoff and corresponding labels.

    Args:
        value (float): The numeric value to be binned.
        cutoff (list of float): The cutoff values for binning.
        labels (list of str): The labels corresponding to each bin.
    Returns:
        str: The label corresponding to the bin in which the value falls.
    """
    for cutoff, label in zip(cutoff, labels):
        if value < cutoff:
            return label
    return labels[-1]

def missing(value):
    """
    Checks whether the value is missing or not

    Args:
        value: the value to check

    Returns:
        boolean: missing or not
    """
    return value is None or value in ("", "NA", "NaN", "nan", "null", "NULL")

def load_lego_sets(location):
    """
    Load LEGO set data from a CSV file.

    Args:
        location (str): File path
    Returns:
        tuple: A tuple containing the header, features, and labels.
    """
    rows = []
    for fname in sorted(glob.glob(os.path.join(location, "*.csv"))):
        with open(fname, "r", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    header = ["era", "theme_group", "pieces", "minifigs", "min_age", "packaging"]
    X = []
    y = []
    for row in rows: 
        if row["category"] != "Normal" or missing(row.get("US_retailPrice")) or missing(row.get("pieces")):
            continue
        era = bin_value(int(row["year"]), [2010, 2018], ["before 2010", "2010-2017", "2018-2025"])
        pieces = bin_value(int(row["pieces"]), [50, 150, 300, 600, 1000],
                    ["<50", "50-149", "150-299", "300-599", "600-999", "1000+"])
        n_minifigs = 0 if missing(row.get("minifigs")) else int(row["minifigs"])
        minifigs = bin_value(n_minifigs, [1, 2, 4, 7], ["0", "1", "2-3", "4-6", "7+"])
        age = row.get("agerange_min")
        min_age = "unknown" if missing(age) else bin_value(int(age), [5, 8, 12], ["1-4", "5-7", "8-11", "12+"])
        packaging = row["packagingType"] if row["packagingType"] in ("Box", "Foil pack", "Polybag") else "Other"
        X.append([era, row["themeGroup"], pieces, minifigs, min_age, packaging])
        y.append(bin_value(float(row["US_retailPrice"]), [20, 50], ["low", "medium", "high"]))
    return header, X, y

def save_clean_dataset(header, X, y, fname):
    """Writes the cleaned dataset to a single CSV.

    Args:
        header(list of str): the feature names
        X(list of list of str): the cleaned instances
        y(list of str): the price category labels (parallel to X)
        fname(str): output file path

    """
    with open(fname, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(header + ["price_category"])
        for instance, label in zip(X, y):
            writer.writerow(instance + [label])

def load_lego_raw(location):
    """Loads the same filtered LEGO sets as load_lego_sets, but keeps raw numeric values for analysis.

    Args:
        location (str): File path.
    Returns:
        list of dict: one dict per set with keys "year", "theme_group", "pieces", "minifigs", "price"
    """
    rows = []
    for fname in sorted(glob.glob(os.path.join(location, "*.csv"))):
        with open(fname, "r", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    raw = []
    for row in rows:
        if row["category"] != "Normal" or missing(row.get("US_retailPrice")) or missing(row.get("pieces")):
            continue
        raw.append({"year": int(row["year"]),
                    "theme_group": row["themeGroup"],
                    "pieces": int(row["pieces"]),
                    "minifigs": 0 if missing(row.get("minifigs")) else int(row["minifigs"]),
                    "price": float(row["US_retailPrice"])})
    return raw


def summary_statistics(values):
    """Computes basic summary statistics for a list of numbers.

    Args:
        values (list of float): the numbers
    Returns:
        dict: count, min, max, mean, and median
    """
    sorted_values = sorted(values)
    n = len(sorted_values)
    if n % 2 == 1:
        median = sorted_values[n // 2]
    else:
        median = (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
    return {"count": n, "min": sorted_values[0], "max": sorted_values[-1],
            "mean": round(sum(sorted_values) / n, 2), "median": median}