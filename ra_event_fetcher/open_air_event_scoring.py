import pandas as pd
import re

class OpenAirEventScorer:
    """
    Scores Resident Advisor events based on predefined keyword categories,
    interest count, and promotional link availability to identify relevant admins.
    """

    def __init__(self, csv_path):
        # Load events CSV into DataFrame
        self.df = pd.read_csv(csv_path)
        self.excluded_venues = [
            "berghain", "sisyphos", "about blank", "://about blank", "oxi", "suicide club",
            "watergate", "kitkat", "kater blau", "sisy", "sisyphus", "tresor", "renate", "anomalie",
            "polygon", "ava club", "metropol", "club ost", "else", "birgit", "yaam", "gate", "rummels bucht",
            "mensch meier", "holzmarkt", "ipse", "sameheads", "paloma", "panorama bar", "aeden", "void", "club der visionaere",
            "mahalla", "oxiberlin", "water-gate", "watergate", "zenner", "radialsystem", "minimal bar", "golden gate", "kantine am berghain",
            "gretchen", "ava club", "möbel-olfe", "humboldthain", "zur klappe", "RSO.Berlin", "lido", "recede club", "ritter butzke",
            "badehaus", "minimal bar", "cassiopeia", "schwuz", "funkhaus", "neue zukunft", "nationalgalerie", "kreuzwerk", "klub verboten",
        ]

        # Define expanded keyword categories
        self.tags = {
            "open_air": [
                "open-air", "open air", "draussen", "draußen",
                "outdoor", "free open-air", "outdoor session", "mayday", "underground",
                "im freien", "frei", "außen", "aussen", "picnic", "picknick", "gathering",
                "free entry", "openair", "wiese"
            ],
            "event_format": [
                "festival", "daytime event", "daytimer", "rave", "free rave",
            ],
            "location": [
                "volkspark", "hasenheide", "draußen", "outside", "tba",
                "garten", "garden", "secret", "tba", "backyard", "hof", "hinterhof", "off location",
                "off-location", "auf anfrage", "park", "park session", "natur", "outdoor area",
                "area", "ufer", "wasser", "water", "see", "kanal", "spree", "spreeufer",
                "treptower park", "görlitzer park", "tempelhofer feld", "tempelhof",
                "mauerpark", "rummelsburger bucht", "grünfläche", "u1", "u2", "u3", "u4",
                "u5", "u6", "u7", "u8", "u9", "s1", "s2", "s3", "s4", "s5", "s7", "s8",
                "s9", "tram", "s-bahn", "u-bahn", "bahnhof", "secret", "rave", 
            ],
            "organizer_info": [
                "collective", "kollektiv", "linktree", "insta", "instagram", "facebook",
                "signal", "threema", "twitter", "telegram", "organisator", "organizer",
                "organisiert von", "organized by", "organised by", "brought to you by",
                "presented by", "veranstaltet von", "kontakt", "booking", "bookings",
                "email", "mail", "kontaktformular", "contact"
            ],
            "sound_references": [
                "sound", "soundsystem", "sound system", "system", "sonic", "pa", "audio",
                "powered by", "sound by", "funktion-one", "lambda labs", "void acoustics",
                "soundsystem provided by", "l-acoustics", "db technologies", "meyer sound",
                "d&b audiotechnik", "martin audio", "turbosound"
            ]
        }

    def preprocess_text(self, row):
        """
        Combine relevant text fields and preprocess them for keyword matching.
        """
        combined_text = ' '.join(str(row[field]) for field in ["Content", "Event Name", "Genres", "Promoters", "Venue", "Cost", "Promotional Links"]).lower()
        combined_text = re.sub(r'[^\w\s]', ' ', combined_text)  # Remove punctuation
        return combined_text

    def count_tags(self, text, category):
        """
        Count occurrences of each tag in a given category within the provided text.
        """
        return {tag: len(re.findall(r'\b' + re.escape(tag) + r'\b', text)) for tag in self.tags[category] if tag in text}

    def calculate_event_score(self, row):
        """
        Calculate the event score based on weighted category tags, interested count, and promotional links.
        """
        text = self.preprocess_text(row)
        tag_details = {}

        # Calculate score with category weights
        score = 0
        weights = {
            "open_air": 15,
            "event_format": 5,
            "location": 20,
            "organizer_info": 10,
            "sound_references": 10
        }

        for category, weight in weights.items():
            tags_found = self.count_tags(text, category)
            tag_details[category] = tags_found
            score += sum(tags_found.values()) * weight

        # Additional score components
        interested_score = int(row["Interested Count"]) // 100  # 1 point per 100 interested
        promo_link_score = 5 if pd.notnull(row["Promotional Links"]) and len(str(row["Promotional Links"])) > 0 else 0

        score += interested_score + promo_link_score

        # Penalty for event cost with increasing severity
        cost_penalty = 0
        cost_str = str(row["Cost"]).strip().lower()
        if pd.notnull(row["Cost"]) and cost_str not in ["free", "0", "0€", "frei", "spende", "donation"]:
            numeric_cost = re.findall(r'\d+', cost_str)
            if numeric_cost:
                numeric_cost = int(numeric_cost[0])
                if numeric_cost <= 5:
                    cost_penalty = 1
                elif numeric_cost <= 15:
                    cost_penalty = 2
                elif numeric_cost <= 30:
                    cost_penalty = 4
                else:
                    cost_penalty = 8
            else:
                cost_penalty = 2  # Default penalty if numeric value is unclear

        score -= cost_penalty
        
        # Strong penalty for indoor/club-related keywords
        indoor_penalty_terms = [
            "club", "bar", "berghain", "sisyphos", "renate", "about blank", "tresor", "void", "kater", "suicide", "kitkat",
            "indoor", "nacht", "nightclub", "afterhour", "inside", "clubnight", "diskothek", "disco", "galerie", "galery", "festival", "klub", 
        ]
        if any(term in text for term in indoor_penalty_terms):
            score -= 15
        
        return pd.Series([score, tag_details])

    def score_events(self):
        """
        Apply scoring to all events and store the results in the DataFrame.
        """
        self.df = self.df.drop_duplicates(subset=["Content"])
        pattern = '|'.join([re.escape(v) for v in self.excluded_venues])
        self.df = self.df[~self.df['Venue'].str.lower().str.contains(pattern, na=False)]
        self.df[["Event Score", "Tag Details"]] = self.df.apply(self.calculate_event_score, axis=1)

    def aggregate_admin_scores(self):
        """
        Aggregate average event scores by admin and return a sorted DataFrame of admins.
        """
        admin_scores = self.df.groupby("Admin")["Event Score"].mean().reset_index()
        admin_scores_sorted = admin_scores.sort_values(by="Event Score", ascending=False).reset_index(drop=True)
        return admin_scores_sorted

    def save_admin_scores(self, admin_output="admin_scores.csv", events_output="events_with_scores.csv"):
        """
        Save the aggregated admin scores to a CSV file.
        """
        admin_scores_df = self.aggregate_admin_scores()
        admin_scores_df.to_csv(admin_output, index=False)
        self.df.to_csv(events_output, index=False)
        print(f"Admin scores saved to {admin_output}")
        print(f"Event scores saved to {events_output}")

