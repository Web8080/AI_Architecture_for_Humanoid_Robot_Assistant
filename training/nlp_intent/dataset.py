"""
Title: NLP Intent Dataset (Synthetic)
Author: Victor Ibhafidon

Builds a synthetic, template based dataset for intent classification.

Seed phrases are derived from the intent aliases in
src/intent_router/router.py, parsed from source with the ast module
so this module does not import the router or any heavy dependency.
All other examples are synthetic template examples written for this
pipeline, with slot fills for objects, rooms, names and times so
they read like real commands. This is synthetic data. It is not
recorded speech and it is not labelled real user data.
"""

import ast
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
EXAMPLES_PER_CLASS = 60

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTER_PATH = REPO_ROOT / "src" / "intent_router" / "router.py"

OBJECTS = [
    "cup", "mug", "book", "phone", "keys", "bottle", "plate", "towel",
    "remote", "bag", "box", "apple", "spoon", "notebook", "charger",
    "glasses", "wallet", "umbrella", "jacket", "toy",
]
ROOMS = [
    "kitchen", "living room", "bedroom", "bathroom", "hallway",
    "office", "dining room", "garden", "front door", "study",
]
NAMES = [
    "Victor", "Sarah", "James", "Emma", "David", "Mary", "John",
    "Anna", "Michael", "Lucy",
]
TIMES = [
    "7 am", "8 am", "9 am", "10 am", "12 pm", "3 pm", "5 pm",
    "6 pm", "7 pm", "8 pm",
]
SURFACES = [
    "table", "counter", "shelf", "desk", "sofa", "chair", "cabinet",
    "bedside table", "kitchen counter", "coffee table",
]
HAZARDS = [
    "smoke", "fire", "broken glass", "water on the floor",
    "a fallen chair", "a hot pan", "a spilled drink", "an open flame",
    "a blocked doorway", "a trailing cable",
]
FOODS = ["water", "tea", "coffee", "juice", "milk", "soup"]
CLOTHES = ["shirt", "towel", "jacket", "blanket", "trousers", "dress"]
COUNTABLES = ["chairs", "cups", "books", "people", "boxes", "plates",
              "bottles", "toys", "windows", "doors"]
TASKS = [
    "clean the kitchen", "water the plants", "tidy the living room",
    "prepare lunch", "charge your battery", "check the doors",
    "organise the shelf", "fold the laundry",
]
EVENTS = [
    "dentist appointment", "team meeting", "doctor visit",
    "birthday dinner", "school run", "work call", "gym session",
    "family lunch",
]
FACTS = [
    "my keys are on the desk", "the meeting is on Friday",
    "my favourite colour is blue", "the Wi-Fi password changed",
    "Sarah likes tea without sugar", "the car needs fuel",
    "my passport is in the drawer", "lunch is at noon",
]
SONGS = ["a song", "some music", "a lullaby", "a birthday song",
         "a cheerful song", "a quiet song"]
GENRES = ["jazz music", "classical music", "pop music", "calm music",
          "rock music", "piano music"]

# Synthetic human sentence templates per canonical intent. Slot names
# in braces are filled from the pools above. Every template here is
# synthetic and was written for this pipeline.
TEMPLATES = {
    "object_grasp": [
        "pick up the {object}", "please pick up the {object} from the {surface}",
        "grab the {object} for me", "can you grasp the {object} on the {surface}",
        "hold the {object} carefully", "take hold of the {object}",
        "pick the {object} up from the {surface}", "grab that {object} please",
        "please grasp the {object} near the {surface}", "hold onto the {object}",
        "pick up my {object} from the {room}", "can you pick up the {object}",
    ],
    "object_place": [
        "put the {object} on the {surface}", "place the {object} on the {surface} please",
        "set the {object} down on the {surface}", "put down the {object}",
        "please place my {object} on the {surface}", "put the {object} in the {room}",
        "set down the {object} gently", "place that {object} by the {surface}",
        "put my {object} back on the {surface}", "can you put the {object} down",
        "place the {object} next to the {surface}", "set the {object} on the {surface} in the {room}",
    ],
    "object_transfer": [
        "bring me the {object}", "fetch the {object} for me please",
        "get me the {object}", "hand me the {object}",
        "give the {object} to {name}", "bring the {object} to {name}",
        "please bring my {object} here", "can you get the {object} for {name}",
        "hand the {object} over to {name}", "give me my {object} please",
        "fetch my {object} and bring it to me", "bring {name} the {object}",
    ],
    "object_fetch_from_location": [
        "fetch the {object} from the {room}", "go and get the {object} from the {room}",
        "bring the {object} from the {room} to me", "get my {object} from the {surface} in the {room}",
        "fetch my {object} from the {surface} in the {room}", "retrieve the {object} from the {room}",
        "go to the {room} and fetch the {object}", "bring me the {object} that is in the {room}",
        "collect the {object} from the {room} please", "pick up the {object} in the {room} and bring it here",
        "get the {object} from the {room} and bring it to {name}", "fetch the {object} from beside the {surface}",
    ],
    "object_open": [
        "open the {object}", "please open the door to the {room}",
        "can you open the {object} for me", "open the cabinet in the {room}",
        "open my {object} please", "please open the window in the {room}",
        "open the box on the {surface}", "could you open the {object}",
        "open the fridge in the kitchen", "please open the {object} carefully",
        "open the drawer in the {room}", "can you open this {object} please",
    ],
    "object_close": [
        "close the {object}", "please close the door to the {room}",
        "can you close the {object} for me", "close the cabinet in the {room}",
        "close my {object} please", "please close the window in the {room}",
        "close the box on the {surface}", "could you close the {object}",
        "close the fridge in the kitchen", "please close the {object} gently",
        "close the drawer in the {room}", "can you close this {object} please",
    ],
    "object_pour": [
        "pour some {food} into the cup", "please pour {food} for {name}",
        "pour the {food} into a glass", "can you pour me some {food}",
        "pour {food} into the mug on the {surface}", "please pour a glass of {food}",
        "pour the bottle of {food} into the cup", "could you pour {food} for me",
        "pour some {food} for {name} please", "please pour the {food} carefully",
        "pour me a cup of {food}", "can you pour the {food} into that glass",
    ],
    "object_stack": [
        "stack the {countable} neatly", "please stack the {object} on the others",
        "stack these {countable} on the {surface}", "can you stack the {countable} in the {room}",
        "make a neat stack of the {countable}", "stack the {countable} in a pile please",
        "please stack my {countable} together", "stack the {object} on top of the pile",
        "could you stack those {countable}", "stack the {countable} by the {surface}",
        "please make a stack with the {countable}", "stack all the {countable} neatly please",
    ],
    "object_sort": [
        "sort the {countable} by colour", "please sort the {countable} in the {room}",
        "sort these {countable} into groups", "can you sort my {countable}",
        "organise and sort the {countable} on the {surface}", "sort the {object} collection please",
        "please sort the {countable} by size", "sort those {countable} for me",
        "could you sort the {countable} into piles", "sort the {countable} in the box",
        "please sort everything on the {surface}", "sort my {countable} neatly please",
    ],
    "object_clean": [
        "clean the {surface}", "please clean the {object}",
        "wipe and clean the {surface} in the {room}", "can you clean my {object}",
        "clean up the {room} please", "please clean the {surface} after lunch",
        "wash and clean the {object}", "could you clean the {room}",
        "clean the {object} on the {surface}", "please tidy and clean the {room}",
        "clean up after {name} in the {room}", "can you clean that {surface} please",
    ],
    "object_fold": [
        "fold the {clothes}", "please fold my {clothes}",
        "fold the {clothes} on the {surface}", "can you fold these clothes",
        "fold the laundry in the {room}", "please fold the {clothes} neatly",
        "could you fold my {clothes} for me", "fold that {clothes} please",
        "please fold all the {clothes}", "fold the {clothes} and put it away",
        "can you fold the washing in the {room}", "fold my {clothes} on the bed",
    ],
    "object_cut": [
        "cut the apple into slices", "please cut the bread on the {surface}",
        "can you cut this {object} in half", "cut the paper for {name}",
        "please cut the vegetables in the kitchen", "cut the string please",
        "could you cut the cake for {name}", "cut my sandwich in half please",
        "please cut the {object} carefully", "cut the fruit on the {surface}",
        "can you cut that box open", "cut the ribbon please",
    ],
    "navigate_to": [
        "go to the {room}", "please go to the {room}",
        "navigate to the {room}", "walk to the {room} please",
        "move to the {room}", "can you go to the {room} for me",
        "head to the {room} please", "please walk over to the {room}",
        "go into the {room}", "navigate to the {surface} in the {room}",
        "please move over to the {room}", "could you go to the {room}",
    ],
    "turn_direction": [
        "turn left", "turn right please", "turn around",
        "please turn to your left", "turn towards the {room}",
        "can you turn right at the {room}", "turn left towards the {surface}",
        "please turn around slowly", "turn to face {name}",
        "turn right and face the {room}", "please turn left now",
        "could you turn around please",
    ],
    "move_direction": [
        "move forward", "move backward please", "go forward slowly",
        "please move ahead a little", "move back a step",
        "can you move forward towards the {room}", "go backward carefully",
        "please step forward", "move a little to the side",
        "go ahead slowly please", "move forward two steps",
        "please move backwards away from the {surface}",
    ],
    "follow_person": [
        "follow me", "please follow {name}", "follow me closely please",
        "can you follow {name} please", "come with me and follow me",
        "follow {name} around the house", "please follow me carefully",
        "follow the person in front of you", "could you follow {name}",
        "follow me and stay close", "please follow {name} to the {room}",
        "follow me please robot",
    ],
    "navigate_to_user": [
        "come here", "please come over here", "come to me please",
        "can you come here {name} is waiting", "come over to me",
        "please come and stand by me", "come here robot",
        "could you come over here please", "come to where I am standing",
        "please come closer to me", "come here and help me",
        "come over here now please",
    ],
    "follow_to_location": [
        "follow me to the {room}", "follow {name} to the {room} please",
        "come with me to the {room} and follow me there",
        "follow me into the {room}", "please follow {name} into the {room}",
        "follow me over to the {surface}", "follow {name} to the {surface} please",
        "come following me to the {room}", "follow me down to the {room}",
        "please follow me to the {room} now", "follow {name} over to the {room}",
        "follow me to where {name} is in the {room}",
    ],
    "stop_movement": [
        "stop moving", "halt please", "wait there",
        "freeze and stay still", "please stop and wait",
        "stop right there", "wait a moment please",
        "halt and stand still", "please wait here",
        "stop walking and wait", "freeze please robot",
        "wait for me here please",
    ],
    "visual_scene_description": [
        "what do you see", "describe the scene in the {room}",
        "look around and tell me what you see", "describe what is in the {room}",
        "what can you see in front of you", "please describe the {room}",
        "look around the {room} and describe it", "tell me what the {room} looks like",
        "describe the scene around you", "what do you see near the {surface}",
        "please look around and describe everything", "can you describe what you see",
    ],
    "visual_count_objects": [
        "how many {countable} are there", "count the {countable} in the {room}",
        "how many {countable} can you see", "please count the {countable}",
        "count how many {countable} are on the {surface}",
        "how many people are in the {room}", "can you count the {countable} for me",
        "tell me how many {countable} there are", "count the {countable} by the {surface}",
        "how many {countable} are in the box", "please count all the {countable}",
        "how many {countable} do you see in the {room}",
    ],
    "visual_locate_object": [
        "where is the {object}", "find the {object} please",
        "where is my {object}", "can you find my {object} in the {room}",
        "locate the {object} for me", "where did I leave the {object}",
        "find my {object} near the {surface}", "please locate the {object}",
        "where is the {object} in the {room}", "could you find the {object}",
        "search for my {object} please", "where can I find the {object}",
    ],
    "face_recognition": [
        "who is this person", "recognise the face of {name}",
        "identify the person in front of you", "who is standing in the {room}",
        "do you recognise {name}", "please identify who this is",
        "who is that person near the {surface}", "can you recognise this face",
        "identify {name} from their face", "who is the visitor at the door",
        "please tell me who this person is", "recognise the person by the {room}",
    ],
    "greeting": [
        "hello robot", "hi there", "hey robot how are you",
        "good morning robot", "hello {name} is here",
        "hi robot good to see you", "good afternoon", "hey there robot",
        "hello and good morning", "hi how are you today",
        "good evening robot", "hello please come and say hello",
    ],
    "farewell": [
        "goodbye robot", "bye for now", "see you later robot",
        "goodbye {name} is leaving", "bye robot see you tomorrow",
        "see you soon", "good night robot goodbye",
        "bye bye for now", "goodbye and thank you",
        "see you in the morning", "bye please wave goodbye",
        "goodbye until next time",
    ],
    "tell_joke": [
        "tell me a joke", "tell a funny joke please",
        "can you tell {name} a joke", "please tell us a joke",
        "tell me another joke robot", "make me laugh with a joke",
        "tell a joke about robots", "could you tell a short joke",
        "please tell {name} something funny", "tell us your best joke",
        "I want to hear a joke please", "tell a silly joke for {name}",
    ],
    "tell_story": [
        "tell me a story", "tell a bedtime story please",
        "can you tell {name} a story", "please tell us a story",
        "tell me a short story robot", "tell a story about a robot",
        "could you tell a story for {name}", "please read me a story",
        "tell us your favourite story", "I want to hear a story please",
        "tell a story before bed", "tell {name} a story about the {room}",
    ],
    "sing_song": [
        "sing a song", "sing {song} please", "can you sing for {name}",
        "please sing {song}", "sing me {song} robot",
        "could you sing {song} for us", "sing a song for {name} please",
        "please sing something cheerful", "sing {song} before bed",
        "I would like you to sing {song}", "sing us {song} please",
        "can you sing {song} now",
    ],
    "ask_capabilities": [
        "what can you do", "what are your capabilities",
        "please tell me what you can do", "what tasks can you help with",
        "can you tell {name} what you can do", "what are you able to do robot",
        "list your capabilities please", "what can you help me with at home",
        "tell me about your abilities", "what functions do you have",
        "how can you help {name} today", "what are your skills robot",
    ],
    "ask_identity": [
        "who are you", "please tell me who you are",
        "can you tell {name} who you are", "who are you robot",
        "tell me about yourself who are you", "what kind of robot are you",
        "please introduce yourself who are you", "who made you and who are you",
        "are you a robot who are you", "tell {name} who you are please",
        "who are you and what are you", "could you say who you are",
    ],
    "ask_name": [
        "what is your name", "please tell me your name",
        "can you tell {name} your name", "what do people call you what is your name",
        "tell me your name robot", "what is the name of this robot",
        "please say your name", "could you tell us your name",
        "what name were you given", "tell {name} your name please",
        "how should I call you what is your name", "what is your name please robot",
    ],
    "store_memory": [
        "remember this {fact}", "do not forget that {fact}",
        "save this information {fact}", "please remember that {fact}",
        "store this in your memory {fact}", "remember for later that {fact}",
        "please note down that {fact}", "keep in mind that {fact}",
        "save the detail that {fact}", "remember what I told you {fact}",
        "please store this fact {fact}", "do not forget this {fact}",
    ],
    "recall_memory": [
        "what did I say earlier", "do you remember what I told you",
        "recall what {name} said", "please remind me what I stored",
        "what do you remember about {name}", "recall the information from earlier",
        "do you remember where I put the {object}", "what did I ask you to remember",
        "please recall my saved information", "tell me what you remember",
        "do you remember the detail about the {object}", "recall memory from yesterday please",
    ],
    "plan_task": [
        "plan a task to {task}", "please plan how to {task}",
        "make a plan to {task}", "can you plan the job to {task}",
        "create a task plan to {task}", "plan the steps to {task}",
        "please organise a plan to {task}", "help me plan to {task}",
        "work out a plan to {task}", "plan a schedule of tasks to {task}",
        "could you plan how we will {task}", "make a step by step plan to {task}",
    ],
    "schedule_event": [
        "schedule a {event} at {time}", "please schedule the {event} for {time}",
        "book a {event} at {time} please", "add a {event} to the calendar at {time}",
        "schedule an event for {name} at {time}", "can you schedule my {event}",
        "put the {event} in the diary at {time}", "please book the {event} for tomorrow",
        "schedule a meeting with {name} at {time}", "arrange a {event} at {time} please",
        "add an event at {time} for {name}", "could you schedule the {event}",
    ],
    "set_reminder": [
        "set a reminder for {time}", "remind me at {time} please",
        "set a reminder to call {name}", "please remind me about the {event}",
        "create a reminder for {time}", "can you remind {name} at {time}",
        "set an alarm reminder for {time}", "remind me to {task} at {time}",
        "please set a reminder for the {event}", "make a reminder for {name} at {time}",
        "could you set a reminder please", "remind me later at {time}",
    ],
    "emergency_stop": [
        "emergency stop now", "stop immediately this is an emergency",
        "emergency stop robot", "press the emergency stop",
        "stop right now emergency", "halt immediately emergency stop",
        "emergency stop please stop now", "this is an emergency stop moving",
        "stop all movement emergency", "emergency stop in the {room}",
        "stop now emergency stop", "activate the emergency stop please",
    ],
    "danger_alert": [
        "danger there is {hazard}", "watch out there is {hazard}",
        "danger in the {room} there is {hazard}",
        "alert danger {hazard} near the {surface}",
        "watch out {name} there is {hazard}",
        "danger alert {hazard} in the {room}",
        "there is danger {hazard} please help",
        "warning danger there is {hazard}",
        "watch out for {hazard} in the {room}",
        "danger {hazard} by the {surface}",
        "alert everyone there is {hazard}",
        "danger please warn {name} about {hazard}",
    ],
    "caution_warning": [
        "be careful in the {room}", "please be careful near the {surface}",
        "take care and be careful {name}", "be careful with the {object}",
        "please use caution in the {room}", "be careful the floor may be slippery",
        "take care when you move near the {surface}", "be careful please robot",
        "use caution around the {object}", "please be careful and move slowly",
        "be careful near {name}", "take care in the {room} please",
    ],
    "check_safety": [
        "check if the {room} is safe", "please check safety in the {room}",
        "is the {room} safe to enter", "check the safety of the {room}",
        "please do a safety check in the {room}",
        "can you check that the {room} is safe",
        "check for hazards and confirm safety in the {room}",
        "please verify the {room} is safe",
        "do a safety check near the {surface}",
        "check safety before {name} enters the {room}",
        "is it safe in the {room} please check",
        "please inspect the {room} for safety",
    ],
    "control_lights": [
        "turn on the lights in the {room}", "turn off the lights please",
        "please switch on the light in the {room}",
        "turn the lights off in the {room}", "can you turn on the lights",
        "switch off the lights in the {room} please",
        "please turn the light on for {name}",
        "dim the lights in the {room}", "turn on the lamp in the {room}",
        "please switch the lights off", "turn the {room} lights on please",
        "could you turn off the light",
    ],
    "control_tv": [
        "turn on the tv", "turn off the television please",
        "please switch on the tv in the {room}",
        "turn the tv off now", "can you turn on the television",
        "switch off the tv in the {room} please",
        "please turn the television on for {name}",
        "change the channel on the tv", "turn up the tv volume",
        "please switch the tv off", "turn the {room} tv on please",
        "could you turn off the television",
    ],
    "control_music": [
        "play some music", "stop the music please",
        "please play {genre}", "can you play music for {name}",
        "play {genre} in the {room}", "please stop playing music",
        "turn on the music please", "play a playlist of {genre}",
        "could you play some {genre}", "stop the music in the {room}",
        "please play music at {time}", "play {genre} for {name} please",
    ],
}

SLOT_POOLS = {
    "object": OBJECTS, "room": ROOMS, "name": NAMES, "time": TIMES,
    "surface": SURFACES, "hazard": HAZARDS, "food": FOODS,
    "clothes": CLOTHES, "countable": COUNTABLES, "task": TASKS,
    "event": EVENTS, "fact": FACTS, "song": SONGS, "genre": GENRES,
}


def parse_router_maps(router_path=ROUTER_PATH):
    """Parse intent maps from router source with ast, no import."""
    tree = ast.parse(Path(router_path).read_text(encoding="utf-8"))
    normalization = {}
    engine_keys = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "update"):
            continue
        owner = func.value
        if not isinstance(owner, ast.Attribute):
            continue
        if owner.attr not in ("intent_normalization_map",
                              "intent_engine_map"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Dict):
            continue
        for key, value in zip(node.args[0].keys, node.args[0].values):
            if not isinstance(key, ast.Constant):
                continue
            if owner.attr == "intent_normalization_map":
                if isinstance(value, ast.Constant):
                    normalization[key.value] = value.value
            else:
                engine_keys.append(key.value)
    canonical = sorted(set(normalization.values()) | set(engine_keys))
    return normalization, sorted(set(engine_keys)), canonical


def _normalize(text):
    return re.sub(r"\s+", " ", text.lower().strip().strip("."))


def build_dataset(seed=SEED, examples_per_class=EXAMPLES_PER_CLASS):
    """Return (texts, labels, info) for the synthetic dataset.

    Seed phrases come from repo intent aliases with underscores
    replaced by spaces. The rest are synthetic template examples.
    Examples are deduplicated within and across classes. If the same
    text would belong to two classes it is dropped as ambiguous.
    """
    normalization, engine_keys, canonical = parse_router_maps()
    missing = [c for c in canonical if c not in TEMPLATES]
    if missing:
        raise ValueError(f"No synthetic templates for intents: {missing}")

    rng = random.Random(seed)
    per_class = {}
    seed_phrase_count = 0
    for intent in canonical:
        seen = set()
        examples = []
        aliases = [a for a, c in normalization.items() if c == intent]
        if not aliases:
            aliases = [intent]
        for alias in sorted(aliases):
            text = _normalize(alias.replace("_", " "))
            if text not in seen:
                seen.add(text)
                examples.append(text)
                seed_phrase_count += 1
        templates = list(TEMPLATES[intent])
        # Synthetic phrasing variants so slot free templates still
        # produce enough unique synthetic examples per class.
        variants = [("", ""), ("please ", ""), ("robot ", ""),
                    ("", " please"), ("hey robot ", ""), ("", " now")]
        target = examples_per_class + 15
        attempts = 0
        while len(examples) < target and attempts < 10000:
            attempts += 1
            template = templates[attempts % len(templates)]
            prefix, suffix = variants[
                (attempts // len(templates)) % len(variants)]
            slots = {}
            for slot in re.findall(r"\{(\w+)\}", template):
                slots[slot] = rng.choice(SLOT_POOLS[slot])
            text = template.format(**slots)
            if prefix and prefix.strip() not in text:
                if not (prefix == "please " and
                        text.startswith(("can you", "could you"))):
                    text = prefix + text
            if suffix and suffix.strip() not in text:
                text = text + suffix
            text = _normalize(text)
            if text not in seen:
                seen.add(text)
                examples.append(text)
        if len(examples) < examples_per_class:
            raise ValueError(
                f"Only {len(examples)} synthetic examples for {intent}")
        per_class[intent] = examples

    # Drop any text that appears under more than one label.
    owners = defaultdict(set)
    for label, texts in per_class.items():
        for text in texts:
            owners[text].add(label)
    ambiguous = {t for t, labels in owners.items() if len(labels) > 1}
    texts, labels = [], []
    for label in canonical:
        kept = [t for t in per_class[label] if t not in ambiguous]
        for text in kept[:examples_per_class]:
            texts.append(text)
            labels.append(label)
    info = {
        "canonical_intents": canonical,
        "class_count": len(canonical),
        "alias_count": len(normalization),
        "engine_intent_count": len(engine_keys),
        "seed_phrase_count": seed_phrase_count,
        "ambiguous_dropped": len(ambiguous),
        "examples_per_class_target": examples_per_class,
        "counts_per_class": dict(sorted(Counter(labels).items())),
        "total_examples": len(texts),
        "data_kind": "synthetic template based, seed phrases from repo",
        "seed": seed,
    }
    return texts, labels, info


def stratified_split(texts, labels, seed=SEED,
                     train_frac=0.70, val_frac=0.15):
    """Stratified train, validation and test split with a fixed seed.

    The test split is held out. It must not be used for training or
    model selection.
    """
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for index, label in enumerate(labels):
        by_label[label].append(index)
    splits = {"train": [], "validation": [], "test": []}
    for label in sorted(by_label):
        indices = list(by_label[label])
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        splits["train"].extend(indices[:n_train])
        splits["validation"].extend(indices[n_train:n_train + n_val])
        splits["test"].extend(indices[n_train + n_val:])
    result = {}
    for name, indices in splits.items():
        rng.shuffle(indices)
        result[name] = ([texts[i] for i in indices],
                        [labels[i] for i in indices])
    return result
