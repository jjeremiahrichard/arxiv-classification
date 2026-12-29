# Section 1: Import packages and choose the API window

import csv                                  # Write request logs
from datetime import datetime, timezone     # Record dates and times
import json                                 # Save and reload paper records
import time                                 # Pause between requests
from urllib.parse import urlencode          # Format the search query
from urllib.request import urlopen          # Send requests to arXiv
from xml.etree import ElementTree            # Read arXiv's XML response

# Load categories, collection dates, and output folders from settings.py
from settings import CATEGORIES, START, END, RAW, LOGS

# Request up to 500 paper records at a time
PAGE_SIZE = 500

# Identify XML field groups: paper details, arXiv metadata, and search totals
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "x": "http://arxiv.org/schemas/atom",
    "o": "http://a9.com/-/spec/opensearch/1.1/"
}


# Section 2: Read paper details from one arXiv response
def parse_page(body, category, start):
    """Return the total matching papers and this batch's paper records."""

    # Convert XML response into a structure Python can search
    feed = ElementTree.fromstring(body)

    # Read the total number of matches across all batches
    total = int(feed.findtext("o:totalResults", namespaces=NS))
    records = []

    # Read each paper included in this batch
    for entry in feed.findall("a:entry", NS):
        primary = entry.find("x:primary_category", NS)

        # Stop if an entry lacks the required primary category
        if primary is None:
            raise ValueError(entry.findtext("a:summary", namespaces=NS))

        # Collect all subject categories listed for this paper
        category_codes = []
        for tag in entry.findall("a:category", NS):
            category_codes.append(tag.get("term"))

        # Record the search source and the paper's categories
        record = {
            "query_category": category,
            "start_index": start,
            "primary_category": primary.get("term"),
            "categories": category_codes,
        }

        # Match our column names to the corresponding XML fields
        fields = {
            "id": "a:id",
            "title": "a:title",
            "abstract": "a:summary",
            "submitted": "a:published",
            "comment": "x:comment",
            "journal_ref": "x:journal_ref",
        }

        # Add the paper's text and metadata to its record
        for name, tag in fields.items():
            record[name] = entry.findtext(tag, namespaces=NS)

        records.append(record)

    return total, records


# Section 3: Problem 1(a) — Download and log one page at a time

# Run collection only when this script is executed directly
if __name__ == "__main__":

    # Create a raw-data folder named after the collection dates
    window = RAW / f"{START}_{END}"
    window.mkdir(exist_ok=True)

    # Locate the request log and check whether it needs column headings
    log_path = LOGS / "api_requests.csv"
    new_log = not log_path.exists()

    # Append new log rows without erasing previous requests
    with log_path.open("a", newline="", encoding="utf-8") as log_file:
        log = csv.writer(log_file)
        if new_log:
            log.writerow(["timestamp_utc", "query", "start", "count", "success", "error"])

        # Also pause before a resumed run's first request.
        # Search each category using the same submission-date window
        for category in CATEGORIES:
            query = f"cat:{category} AND submittedDate:[{START} TO {END}]"

            # Begin at the first result and reset this category's paper count
            start = 0
            count = 0

            # Continue through batches until all matching results are processed
            while True:

                # Name the batch using its category and six-digit starting offset
                page_name = f"{category}_{start:06d}"
                page_file = window / f"{page_name}.json"

                # Reuse a completed batch if it was already downloaded
                if page_file.exists():
                    saved_json = page_file.read_text(encoding="utf-8")
                    page = json.loads(saved_json)
                else:

                    # Allow up to four attempts to download this batch
                    for attempt in range(4):

                        # Pause before every request, including retries
                        time.sleep(3.1)

                        # Record the attempt's UTC time and initialize its result count
                        timestamp = datetime.now(timezone.utc).isoformat()
                        returned = 0

                        # Attempt the request, response parsing, and file saving
                        try:

                            # Specify the search, batch size, and oldest-first ordering
                            query_parameters = dict(search_query=query, start=start,
                                                    max_results=PAGE_SIZE,
                                                    sortBy="submittedDate", sortOrder="ascending")

                            # Convert the search settings into a complete API URL
                            params = urlencode(query_parameters)
                            url = "https://export.arxiv.org/api/query?" + params

                            # Send the request with a 60-second timeout and read the response
                            with urlopen(url, timeout=60) as response:
                                body = response.read()

                            # Extract the overall match count and this batch's paper records
                            total, records = parse_page(body, category, start)
                            returned = len(records)

                            # Treat an empty batch as a failure when more results are expected
                            if not records and start < total:
                                raise ValueError(f"Empty page at offset {start} of {total}")

                            # Stop this attempt if the API reports no matches
                            if total == 0:
                                raise ValueError("API reports zero matches for this category")

                            # Keep the total match count alongside this batch's records
                            page = {"total": total, "records": records}

                            # Write the JSON to a temporary file first. Only completed
                            # pages get the .json name used when resuming.

                            # Save the original XML response before any data cleaning
                            xml_path = window / f"{page_name}.xml"
                            xml_path.write_bytes(body)

                            # Save parsed records, then rename the completed temporary file
                            pending = window / f"{page_name}.tmp"
                            pending.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
                            pending.replace(page_file)

                        # Log a failed attempt and allow the retry loop to continue
                        except Exception as error:
                            log.writerow([timestamp, query, start, returned, False, str(error)])
                            log_file.flush()
                            print(category, start, "attempt", attempt + 1, error, flush=True)

                        # Log success and leave the retry loop
                        else:
                            log.writerow([timestamp, query, start, returned, True, ""])
                            log_file.flush()
                            print(category, start, returned, "/", total, flush=True)
                            break

                    # This else runs only if all four attempts fail without a break
                    else:
                        raise SystemExit(f"Retries exhausted for {category} at {start}. Rerun to resume.")

                # Count the records, whether loaded locally or newly downloaded
                records = page["records"]
                count += len(records)

                # Advance the starting offset by the number of records received
                start += len(records)

                # Leave the batch loop once all matching results are processed
                if start >= page["total"]:
                    break

            # Display the total raw records processed for the category
            print(category, "raw records:", count, flush=True)