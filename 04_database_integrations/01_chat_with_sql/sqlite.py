
import sqlite3

# Connect to SQLite
connection = sqlite3.connect("student.db")

# Create cursor
cursor = connection.cursor()

# Create the table
# DROP TABLE resets the table every time you run this script.
cursor.execute("DROP TABLE IF EXISTS STUDENT")

table_info = """
CREATE TABLE STUDENT (
    NAME VARCHAR(20),
    DEPARTMENT VARCHAR(25),
    SECTION VARCHAR(10),
    MARKS INT
)
"""

cursor.execute(table_info)

# Insert records
cursor.execute("INSERT INTO STUDENT VALUES('Sahil', 'Data Science', 'A', 90)")
cursor.execute("INSERT INTO STUDENT VALUES('Jhon', 'Data Science', 'B', 100)")
cursor.execute("INSERT INTO STUDENT VALUES('Mukesh', 'Data Science', 'A', 86)")
cursor.execute("INSERT INTO STUDENT VALUES('Jacob', 'DEVOPS', 'A', 50)")
cursor.execute("INSERT INTO STUDENT VALUES('Dipesh', 'DEVOPS', 'A', 50)")

# Display all records
print("The inserted records are:")

data = cursor.execute("SELECT * FROM STUDENT")

for row in data:
    print(row)

# Commit changes
connection.commit()

# Close connection
connection.close()
