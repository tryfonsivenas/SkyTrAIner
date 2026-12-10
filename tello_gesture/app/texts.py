# -*- coding: utf-8 -*-
"""All the words the students see, in Greek and English.

T.S: kids read these, keep every sentence short. No technical words in the
student screens (no 'model', 'confidence threshold'...), those stay in the
teacher settings.
"""

MOVES = ["up", "down", "forward", "back", "turn_left", "turn_right"]
NOTHING = "nothing"

ICON = {"up": "⤒", "down": "⤓", "forward": "↑", "back": "↓",
        "turn_left": "↺", "turn_right": "↻", "nothing": "∅"}

T = {
"el": {
    "app_title": "SkyTrAIner · Καθοδήγησε το drone με τα χέρια σου",
    "step1": "1  Μάθε", "step2": "2  Δοκίμασε", "step3": "3  Πέτα",
    "up": "Πάνω", "down": "Κάτω", "forward": "Μπροστά", "back": "Πίσω",
    "turn_left": "Στροφή αριστερά", "turn_right": "Στροφή δεξιά", "nothing": "Τίποτα",

    "teach_intro": "Διάλεξε μια κίνηση για κάθε εντολή και δείξ' τη στην κάμερα. "
                   "Ο υπολογιστής θα μάθει από τα δικά σου παραδείγματα. "
                   "Οι τελείες πάνω στο χέρι σου είναι ό,τι «βλέπει» ο υπολογιστής.",
    "teach_tip": "Συμβουλή: διάλεξε κινήσεις που δεν μοιάζουν μεταξύ τους (π.χ. γροθιά, αντίχειρας πάνω, ανοιχτή παλάμη). "
                 "Κινήσεις με σηκωμένα δάχτυλα, όπως «ένα» και «νίκη», μπερδεύονται εύκολα. "
                 "Κούνησε λίγο το χέρι, πιο κοντά, πιο μακριά, για να μάθει καλύτερα.",
    "hold_to_record": "Κράτα πατημένο",
    "recording": "Γράφω...",
    "examples": "{n} παραδείγματα",
    "nothing_hint": "Χέρι χαλαρό ή κατεβασμένο, χωρίς κίνηση",
    "train": "Μάθε!",
    "training": "Μαθαίνω από τα παραδείγματά σου...",
    "need_more": "Χρειάζονται τουλάχιστον 2 κινήσεις και το «Τίποτα», με 20 παραδείγματα η καθεμία.",
    "trained": "Έμαθα {n} κινήσεις! Πάμε στο «Δοκίμασε».",
    "clear": "Σβήσε",

    "test_intro": "Κάνε μια κίνηση και δες τι καταλαβαίνει ο υπολογιστής.",
    "sees": "Βλέπω:",
    "sure": "Σιγουριά",
    "quiz": "Κάνε το τεστ",
    "quiz_show": "Δείξε: {g}",
    "quiz_ready": "Ετοιμάσου: {g}",
    "quiz_done_ok": "Τέλεια! Όλες οι κινήσεις αναγνωρίζονται. Μπορείς να πετάξεις.",
    "quiz_done_some": "Οι κόκκινες κινήσεις δεν θα δίνουν εντολές. Δείξε τους κι άλλα παραδείγματα στο «Μάθε».",
    "quiz_done_none": "Το «Τίποτα» μπερδεύεται με κινήσεις. Δείξε κι άλλα παραδείγματα «Τίποτα» στο «Μάθε».",
    "ok_card": "Το καταλαβαίνει", "weak_card": "Το μπερδεύει με: {g}", "missed_card": "Δεν το βλέπει καλά",
    "untested": "Κάνε το τεστ πρώτα",
    "not_taught": "Δεν το έμαθες (δεν θα δίνει εντολή)",

    "fly_intro": "Δοκίμασε πρώτα με το εικονικό drone. Μετά με το αληθινό.",
    "virtual": "Εικονικό drone",
    "real": "Αληθινό Tello",
    "connect_steps": "1. Άνοιξε το Tello.\n2. Σύνδεσε τον υπολογιστή στο Wi-Fi TELLO-...\n3. Πάτα «Σύνδεση».",
    "connect": "Σύνδεση",
    "connecting": "Συνδέομαι...",
    "connected": "Συνδέθηκε! Μπαταρία {b}%",
    "no_drone": "Δεν βρίσκω το drone. Είσαι στο Wi-Fi TELLO-...; Αν τα Windows ρωτήσουν, πάτα «Allow».",
    "takeoff": "Απογείωση", "land": "Προσγείωση", "stop": "ΣΤΟΠ",
    "stopped": "Σταμάτησε! Οι έλικες σταμάτησαν.",
    "what_happened": "Τι έγινε;",
    "last_cmd": "Τελευταία εντολή: {c}",
    "blocked_box": "Δεν πάει, θα έβγαινε έξω από την περιοχή πτήσης.",
    "blocked_high": "Δεν πάει πιο ψηλά, είναι το όριο.",
    "blocked_low": "Δεν πάει πιο χαμηλά.",
    "blocked_ground": "Πρώτα απογείωση!",
    "blocked_battery": "Χαμηλή μπαταρία, προσγειώνεται.",
    "no_hand": "Δεν βλέπω χέρι, οπότε δεν κάνω τίποτα.",
    "wait": "Περίμενε...",
    "battery": "Μπαταρία", "height": "Ύψος",
    "you_here": "Εσύ είσαι μπροστά, το drone κοιτάει προς τα κόκκινα",

    "hands_missing": "Ο ανιχνευτής χεριού δεν ξεκίνησε, οπότε δεν μπορώ να μάθω κινήσεις. Ζήτα βοήθεια από τον εκπαιδευτικό και πάτα «Ξανά».",
    "no_camera": "Δεν βρίσκω κάμερα. Κλείσε προγράμματα που τη χρησιμοποιούν (Teams, Zoom) και πάτα «Ξανά».",
    "retry": "Ξανά",
    "teacher": "Για εκπαιδευτικούς",
    "lang": "English",
    "need_training": "Πρώτα μάθε στο drone κάποιες κινήσεις (βήμα 1).",
    "lab_button": "Εργαστηριακή αξιολόγηση (για έρευνα)",
    "lab_need_mode": "Για την εργαστηριακή αξιολόγηση διάλεξε πρώτα εικονικό ή αληθινό drone στο «Πέτα».",
    "lab_ready": "Ετοιμάσου: {g}",
    "lab_show": "Δείξε: {g}",
    "lab_relaxed": "Χέρι χαλαρό, χωρίς κίνηση",
    "lab_away": "Βγάλε το χέρι από την εικόνα",
    "lab_done": "Η εργαστηριακή αξιολόγηση τελείωσε. Το αρχείο καταγραφής είναι στον φάκελο logs.",
    "need_test": "Πρώτα κάνε το τεστ στο βήμα «Δοκίμασε». Μόνο οι κινήσεις που περνούν το τεστ πετάνε.",
    "gate_missing": "Ο έλεγχος χεριού δεν ξεκίνησε, οπότε το αληθινό drone δεν πετά. Ζήτα βοήθεια από τον εκπαιδευτικό.",
    "gate_missing_virtual": "Προσοχή: ο έλεγχος χεριού δεν ξεκίνησε. Το εικονικό drone πετά χωρίς αυτόν.",
    "load_prev": "Συνέχισε με το μοντέλο του προηγούμενου μαθήματος",
    "loaded": "Φόρτωσα το προηγούμενο μοντέλο ({n} κινήσεις). Κάνε ξανά το τεστ πριν πετάξεις.",
    "load_failed": "Δεν μπόρεσα να φορτώσω το προηγούμενο μοντέλο.",
    "save": "Αποθήκευση", "open": "Άνοιγμα",
},
"en": {
    "app_title": "SkyTrAIner · Guide the drone with your hands",
    "step1": "1  Teach", "step2": "2  Test", "step3": "3  Fly",
    "up": "Up", "down": "Down", "forward": "Forward", "back": "Back",
    "turn_left": "Turn left", "turn_right": "Turn right", "nothing": "Nothing",

    "teach_intro": "Pick a movement for each command and show it to the camera. "
                   "The computer will learn from your own examples. "
                   "The dots on your hand are what the computer \"sees\".",
    "teach_tip": "Tip: pick movements that look different from each other (e.g. fist, thumb up, open palm). "
                 "Movements with raised fingers, like \"one\" and \"peace\", are easily mixed up. "
                 "Move your hand a little, closer and further away, so it learns better.",
    "hold_to_record": "Hold to record",
    "recording": "Recording...",
    "examples": "{n} examples",
    "nothing_hint": "Hand relaxed or down, no movement",
    "train": "Learn!",
    "training": "Learning from your examples...",
    "need_more": "You need at least 2 movements and \"Nothing\", with 20 examples each.",
    "trained": "I learned {n} movements! Go to \"Test\".",
    "clear": "Clear",

    "test_intro": "Make a movement and see what the computer understands.",
    "sees": "I see:",
    "sure": "How sure",
    "quiz": "Take the test",
    "quiz_show": "Show: {g}",
    "quiz_ready": "Get ready: {g}",
    "quiz_done_ok": "Great! Every movement is recognised. You can fly.",
    "quiz_done_some": "Red movements will not give commands. Show them more examples in \"Teach\".",
    "quiz_done_none": "\"Nothing\" gets mixed up with movements. Show more \"Nothing\" examples in \"Teach\".",
    "ok_card": "Understood", "weak_card": "Mixed up with: {g}", "missed_card": "Not seen well",
    "untested": "Take the test first",
    "not_taught": "Not taught (gives no command)",

    "fly_intro": "Try the virtual drone first. Then the real one.",
    "virtual": "Virtual drone",
    "real": "Real Tello",
    "connect_steps": "1. Switch on the Tello.\n2. Connect this computer to the TELLO-... Wi-Fi.\n3. Press \"Connect\".",
    "connect": "Connect",
    "connecting": "Connecting...",
    "connected": "Connected! Battery {b}%",
    "no_drone": "I can't find the drone. Are you on the TELLO-... Wi-Fi? If Windows asks, press \"Allow\".",
    "takeoff": "Take off", "land": "Land", "stop": "STOP",
    "stopped": "Stopped! The propellers are off.",
    "what_happened": "What happened?",
    "last_cmd": "Last command: {c}",
    "blocked_box": "Not going, it would leave the flying area.",
    "blocked_high": "Not going higher, that is the limit.",
    "blocked_low": "Not going lower.",
    "blocked_ground": "Take off first!",
    "blocked_battery": "Battery low, landing.",
    "no_hand": "I don't see a hand, so I do nothing.",
    "wait": "Wait...",
    "battery": "Battery", "height": "Height",
    "you_here": "You stand in front, the drone faces the red line",

    "hands_missing": "The hand detector did not start, so I cannot learn movements. Ask your teacher for help and press \"Again\".",
    "no_camera": "I can't find a camera. Close programs that use it (Teams, Zoom) and press \"Again\".",
    "retry": "Again",
    "teacher": "For teachers",
    "lang": "Ελληνικά",
    "need_training": "First teach the drone some movements (step 1).",
    "lab_button": "Lab session (for research)",
    "lab_need_mode": "For a lab session, first choose the virtual or the real drone in \"Fly\".",
    "lab_ready": "Get ready: {g}",
    "lab_show": "Show: {g}",
    "lab_relaxed": "Relaxed hand, no movement",
    "lab_away": "Take your hand out of the picture",
    "lab_done": "Lab session finished. The log is in the logs folder.",
    "need_test": "First take the test in the \"Test\" step. Only movements that pass the test can fly.",
    "gate_missing": "The hand check did not start, so the real drone cannot fly. Ask your teacher for help.",
    "gate_missing_virtual": "Note: the hand check did not start. The virtual drone flies without it.",
    "load_prev": "Continue with last lesson's model",
    "loaded": "Loaded the previous model ({n} movements). Take the test again before flying.",
    "load_failed": "I could not load the previous model.",
    "save": "Save", "open": "Open",
},
}

SAFETY_REASON = {"outside_horizontal_box": "blocked_box", "above_ceiling": "blocked_high",
                 "below_floor": "blocked_low", "not_airborne": "blocked_ground",
                 "battery_below_20": "blocked_battery"}
