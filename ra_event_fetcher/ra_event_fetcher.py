import requests
import json
import time
import csv
import sys
import argparse
from datetime import datetime, timedelta

URL = 'https://ra.co/graphql'
HEADERS = {
    'Content-Type': 'application/json',
    'Referer': 'https://ra.co/events/uk/london',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:106.0) Gecko/20100101 Firefox/106.0'
}
DELAY = 1  # Adjust this value as needed

class RA_event_fetcher:
    """
    A class to fetch and print event details from RA.co
    """

    def __init__(self, areas, eventType, listing_date_gte, listing_date_lte):
        self.payload = self.generate_payload_list(areas, eventType, listing_date_gte, listing_date_lte)

    @staticmethod
    def generate_payload_list(areas, eventType, listing_date_gte, listing_date_lte):
        """
        Generate the payload for the GraphQL request.

        :param areas: The area code to filter events.
        :param eventType: The type of event to filter.
        :param listing_date_gte: The start date for event listings (inclusive).
        :param listing_date_lte: The end date for event listings (inclusive).

        :return: The generated payload.
        """
        with open("graphql_event_list.json", "r") as file:
            payload = json.load(file)

        payload["variables"]["filters"]["areas"]["eq"] = areas
        payload["variables"]["filters"]["listingDate"]["gte"] = listing_date_gte
        payload["variables"]["filters"]["listingDate"]["lte"] = listing_date_lte

        if eventType != 0:
            payload["variables"]["filters"]["eventType"] = {"eq": eventType}
        else:
            payload["variables"]["filters"].pop("eventType", None)

        return payload

    def get_event_list(self, page_number):
        """
        Fetch events for the given page number.

        :param page_number: The page number for event listings.
        :return: A list of events.
        """
        self.payload["variables"]["page"] = page_number
        response = requests.post(URL, headers=HEADERS, json=self.payload)

        try:
            response.raise_for_status()
            data = response.json()
        except (requests.exceptions.RequestException, ValueError):
            print(f"Error: {response.status_code}")
            return []

        if 'data' not in data:
            print(f"Error: {data}")
            return []

        return data["data"]["eventListings"]["data"]
    
    def fetch_all_events(self):
        """
        Fetch all events and return them as a list.

        :return: A list of all events.
        """
        all_events = []
        page_number = 1

        while True:
            events = self.get_event_list(page_number)

            if not events:
                break

            all_events.extend(events)
            page_number += 1
            time.sleep(DELAY)

        return all_events    
    
    def fetch_event_details(self, event_id):
        with open("graphql_event_detail.json", "r") as file:
            payload = json.load(file)

        payload["variables"]["id"] = event_id

        response = requests.post(URL, headers=HEADERS, json=payload)

        try:
            response.raise_for_status()
            data = response.json()
            return data["data"]["event"]
        except (requests.exceptions.RequestException, ValueError) as e:
            print(f"Error Fetching Details for Event-ID {event_id}: {e}")
            return None

    def save_events_to_csv(self, events, output_file="events.csv"):
        """
        Save events to a CSV file.
        :param events: A list of events.
        :param output_file: The output file path. (default: "events.csv")
        """

        with open(output_file, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            # Kopfzeile mit logisch gruppierten Infos
            writer.writerow([
                "Event Name", "Date", "Start Time", "End Time",
                "Venue", "Address", "Event URL",
                "Artists", "Genres", "Promoters",
                "Interested Count", "Cost", "Tickets",
                "Content", "isFestival", "hasSecretVenue", "Live",
                "Admin", "Promotional Links"
            ])

            for event in events:
                event_data = event["event"]
                event_id = event_data['id']

                # Detaillierte Eventdaten abrufen
                details = self.fetch_event_details(event_id)
                if details is None:
                    continue

                # Basisdaten
                title = event_data['title']
                date = event_data['date']
                start_time = event_data['startTime']
                end_time = event_data['endTime']
                venue_name = event_data['venue']['name']
                venue_address = details.get('venue', {}).get('address', '')
                event_url = event_data['contentUrl']

                # Künstler & Kategorien
                artists = ', '.join([artist['name'] for artist in event_data.get('artists', [])])
                genres = ', '.join([genre['name'] for genre in details.get('genres', [])])
                promoters = ', '.join([p['name'] for p in details.get('promoters', [])])

                # Zahlen & Status
                interested = event_data.get('attending', 0)
                cost = details.get('cost', '')
                tickets = ', '.join([
                    f"{t['title']} ({t['priceRetail']} {t['currency']['code']})"
                    for t in details.get('tickets', [])
                ])

                # Beschreibung & Metadaten
                content = details.get('content', '')
                is_festival = details.get('isFestival', False)
                has_secret_venue = details.get('hasSecretVenue', False)
                live = details.get('live', False)

                admin = details.get('admin', {}).get('username', '')
                promo_links = ', '.join([
                    f"{link['title']}: {link['url']}"
                    for link in details.get('promotionalLinks', [])
                ])

                # Alles schreiben
                writer.writerow([
                    title, date, start_time, end_time,
                    venue_name, venue_address, event_url,
                    artists, genres, promoters,
                    interested, cost, tickets,
                    content, is_festival, has_secret_venue, live,
                    admin, promo_links
                ])

                time.sleep(1)  # Friendly delay

def main():
    parser = argparse.ArgumentParser(description="Fetch events from ra.co and save them to a CSV file.")
    parser.add_argument("areas", type=int, help="The area code to filter events.")
    parser.add_argument("eventType", type=int, help="The event type to filter events.")
    parser.add_argument("start_date", type=str, help="The start date for event listings (inclusive, format: YYYY-MM-DD).")
    parser.add_argument("end_date", type=str, help="The end date for event listings (inclusive, format: YYYY-MM-DD).")
    parser.add_argument("-o", "--output", type=str, default="events.csv", help="The output file path (default: events.csv).")
    args = parser.parse_args()

    listing_date_gte = f"{args.start_date}T00:00:00.000Z"
    listing_date_lte = f"{args.end_date}T23:59:59.999Z"

    ra_event_fetcher = RA_event_fetcher(args.areas, args.eventType, listing_date_gte, listing_date_lte)

    ra_events = []
    current_start_date = datetime.strptime(args.start_date, "%Y-%m-%d")

    while current_start_date <= datetime.strptime(args.end_date, "%Y-%m-%d"):
        listing_date_gte = current_start_date.strftime("%Y -%m-%dT00:00:00.000Z")
        ra_event_fetcher.payload = ra_event_fetcher.generate_payload_list(args.areas, args.eventType, listing_date_gte, listing_date_lte)
        events = ra_event_fetcher.fetch_all_events()
        ra_events.extend(events)
        current_start_date += timedelta(days=len(events))
    ra_event_fetcher.save_events_to_csv(ra_events, args.output)


if __name__ == "__main__":
    main()