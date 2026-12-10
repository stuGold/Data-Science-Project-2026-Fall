from mysklearn import myutils
import copy
import csv
from tabulate import tabulate

class MyPyTable:
    """Represents a 2D table of data with column names.

    Attributes:
        column_names (list of str): M column names
        data (list of list of obj): 2D data structure storing mixed type data.
            There are N rows by M columns.
    """

    def __init__(self, column_names=None, data=None):
        """Initializer for MyPyTable.

        Parameters:
            column_names (list of str): initial M column names (None if empty)
            data (list of list of obj): initial table data in shape NxM (None if empty)
        """
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    def pretty_print(self):
        """Prints the table in a nicely formatted grid structure."""
        print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        """Computes the dimension of the table (N x M).

        Returns:
            tuple: (N, M) where N is number of rows and M is number of columns
        """
        return len(self.data), len(self.column_names)

    def get_column(self, col_identifier, include_missing_values=True):
        """Extracts a column from the table data as a list.

        Parameters:
            col_identifier (str or int): string for a column name or int
                for a column index
            include_missing_values (bool): True if missing values ("NA")
                should be included in the column, False otherwise.

        Returns:
            list of obj: 1D list of values in the column

        Raises:
            ValueError: if col_identifier is invalid
        """
        if isinstance(col_identifier, str):
            if col_identifier not in self.column_names:
                raise ValueError("Invalid column name")
            col_index = self.column_names.index(col_identifier)
        elif isinstance(col_identifier, int):
            if not 0 <= col_identifier < len(self.column_names):
                raise ValueError("Invalid column index")
            col_index = col_identifier
        else:
            raise ValueError("Invalid column identifier")

        column = []
        for row in self.data:
            value = row[col_index]
            if include_missing_values or value != "NA":
                column.append(value)
        return column

    def convert_to_numeric(self):
        """Try to convert each value in the table to a numeric type (float).

        Notes:
            Leaves values as-is that cannot be converted to numeric.
        """
        for row in self.data:
            for col_index, value in enumerate(row):
                try:
                    row[col_index] = float(value)
                except ValueError:
                    pass

    def drop_rows(self, row_indexes_to_drop):
        """Remove rows from the table data.

        Parameters:
            row_indexes_to_drop (list of int): list of row indexes to remove from the table data.
        """
        indexes_to_drop = set(row_indexes_to_drop)
        self.data = [row for row_index, row in enumerate(self.data) if row_index not in indexes_to_drop]

    def load_from_file(self, filename):
        """Load column names and data from a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to open and load the contents of.

        Returns:
            MyPyTable: returns self so the caller can write code like
                table = MyPyTable().load_from_file(fname)

        Notes:
            Uses the csv module.
            First row of CSV file is assumed to be the header.
            Calls convert_to_numeric() after load.
        """
        with open(filename, "r", newline="", encoding="utf-8") as infile:
            reader = csv.reader(infile)
            rows = list(reader)
        self.column_names = rows[0]
        self.data = rows[1:]
        self.convert_to_numeric()
        return self

    def save_to_file(self, filename):
        """Save column names and data to a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to save the contents to.

        Notes:
            Uses the csv module.
        """
        with open(filename, "w", newline="", encoding="utf-8") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(self.column_names)
            writer.writerows(self.data)

    def find_duplicates(self, key_column_names):
        """Returns a list of indexes representing duplicate rows.
        Rows are identified uniquely based on key_column_names.

        Parameters:
            key_column_names (list of str): column names to use as row keys.

        Returns:
            list of int: list of indexes of duplicate rows found

        Notes:
            Subsequent occurrence(s) of a row are considered the duplicate(s).
            The first instance of a row is not considered a duplicate.
        """
        key_indexes = [self.column_names.index(name) for name in key_column_names]
        seen_keys = set()
        duplicate_indexes = []
        for row_index, row in enumerate(self.data):
            key = tuple(row[col_index] for col_index in key_indexes)
            if key in seen_keys:
                duplicate_indexes.append(row_index)
            else:
                seen_keys.add(key)
        return duplicate_indexes

    def remove_rows_with_missing_values(self):
        """Remove rows from the table data that contain a missing value ("NA")."""
        self.data = [row for row in self.data if "NA" not in row]

    def replace_missing_values_with_column_average(self, col_name):
        """For columns with continuous data, fill missing values in a column
        by the column's original average.

        Parameters:
            col_name (str): name of column to fill with the original average (of the column).
        """
        values = self.get_column(col_name, include_missing_values=False)
        if not values:
            return
        average = sum(values) / len(values)

        col_index = self.column_names.index(col_name)
        for row in self.data:
            if row[col_index] == "NA":
                row[col_index] = average


    def compute_summary_statistics(self, col_names):
        """Calculates summary stats for this MyPyTable and stores the stats in a new MyPyTable.
            min: minimum of the column
            max: maximum of the column
            mid: mid-value (AKA mid-range) of the column
            avg: mean of the column
            median: median of the column

        Parameters:
            col_names (list of str): names of the numeric columns to compute summary stats for.

        Returns:
            MyPyTable: stores the summary stats computed. The column names and their order
                is as follows: ["attribute", "min", "max", "mid", "avg", "median"]

        Notes:
            Missing values in the columns to compute summary stats
            should be ignored.
            Assumes col_names only contains the names of columns with numeric data.
        """
        header = ["attribute", "min", "max", "mid", "avg", "median"]
        stats = []
        for col_name in col_names:
            values = sorted(self.get_column(col_name, include_missing_values=False))
            if not values:
                continue

            col_min = values[0]
            col_max = values[-1]
            col_mid = (col_min + col_max) / 2
            col_avg = sum(values) / len(values)

            middle = len(values) // 2
            if len(values) % 2 == 1:
                col_median = values[middle]
            else:
                col_median = (values[middle - 1] + values[middle]) / 2

            stats.append([col_name, col_min, col_max, col_mid, col_avg, col_median])
        return MyPyTable(header, stats)

    def perform_inner_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable inner joined
        with other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the inner joined table.
        """
        self_key_indexes = [self.column_names.index(name) for name in key_column_names]
        other_key_indexes = [other_table.column_names.index(name) for name in key_column_names]
        other_extra_indexes = [index for index, name in enumerate(other_table.column_names) if name not in key_column_names]

        header = self.column_names + [other_table.column_names[index] for index in other_extra_indexes]

        joined_rows = []
        for self_row in self.data:
            self_key = [self_row[index] for index in self_key_indexes]
            for other_row in other_table.data:
                other_key = [other_row[index] for index in other_key_indexes]
                if self_key == other_key:
                    joined_rows.append(self_row + [other_row[index] for index in other_extra_indexes])
        return MyPyTable(header, joined_rows)


    def perform_full_outer_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable fully outer joined with
        other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the fully outer joined table.

        Notes:
            Pads attributes with missing values with "NA".
        """
        self_key_indexes = [self.column_names.index(name) for name in key_column_names]
        other_key_indexes = [other_table.column_names.index(name) for name in key_column_names]
        other_extra_indexes = [index for index, name in enumerate(other_table.column_names) if name not in key_column_names]
        header = self.column_names + [other_table.column_names[index] for index in other_extra_indexes]

        joined_rows = []
        matched_other_rows = set()
        for self_row in self.data:
            self_key = [self_row[index] for index in self_key_indexes]
            found_match = False
            for other_index, other_row in enumerate(other_table.data):
                other_key = [other_row[index] for index in other_key_indexes]
                if self_key == other_key:
                    joined_rows.append(
                        self_row + [other_row[index] for index in other_extra_indexes])
                    matched_other_rows.add(other_index)
                    found_match = True
            if not found_match:
                joined_rows.append(self_row + ["NA"] * len(other_extra_indexes))

        for other_index, other_row in enumerate(other_table.data):
            if other_index in matched_other_rows:
                continue
            new_row = []
            for name in header:
                if name in other_table.column_names:
                    new_row.append(other_row[other_table.column_names.index(name)])
                else:
                    new_row.append("NA")
            joined_rows.append(new_row)

        return MyPyTable(header, joined_rows)