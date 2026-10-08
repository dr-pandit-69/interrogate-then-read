from itr.prompts import base as P

GRAMMAR = {
    "fever": "search[<entity>], lookup[<keyword>], finish[SUPPORTS], finish[REFUTES], finish[NOT ENOUGH INFO]",
    "hotpotqa": "search[<entity>], lookup[<keyword>], finish[<answer>]",
    "toolqa": ("Calculate[<formula>], RetrieveAgenda[<query>], RetrieveScirex[<query>], LoadDB[<flights|coffee|airbnb|yelp>], "
               "FilterDB[<column><op><value>, ...], GetValue[<column>], LoadGraph[dblp], NeighbourCheck[<PaperNet|AuthorNet>, <node>], "
               "NodeCheck[<PaperNet|AuthorNet>, <node>], EdgeCheck[<PaperNet|AuthorNet>, <node1>, <node2>], SQLInterpreter[<SQL>], "
               "PythonInterpreter[<one-line Python that sets ans>], Finish[<answer>]"),
}
P.ACTION_GRAMMAR.update(GRAMMAR)

FEVER_GOAL = "Claim: {c} Decide whether Wikipedia SUPPORTS or REFUTES the claim, or whether there is NOT ENOUGH INFO."
FEVER_OBS0 = "You can use search[entity], lookup[keyword] and finish[SUPPORTS | REFUTES | NOT ENOUGH INFO]."
FEVER_EX = [
    (FEVER_GOAL.format(c="Nikolaj Coster-Waldau worked with the Fox Broadcasting Company."), FEVER_OBS0, [
        ("I need to search Nikolaj Coster-Waldau and find if he has worked with the Fox Broadcasting Company.", "search[Nikolaj Coster-Waldau]",
         "[Page: Nikolaj Coster-Waldau]\nNikolaj William Coster-Waldau (born 27 July 1970) is a Danish actor and producer. He graduated from the Danish National "
         "School of Performing Arts in Copenhagen in 1993, and had his breakthrough role in Denmark with the film Nightwatch (1994). He played Jaime Lannister "
         "in the HBO fantasy drama series Game of Thrones. In the U.S., his debut film role was in the war film Black Hawk Down (2001). He then played a "
         "detective in the short-lived Fox television series New Amsterdam (2008), and appeared in the 2009 Fox television film Virtuality, originally intended as a pilot."),
        ("Because he \"appeared in the 2009 Fox television film Virtuality\", he should have worked with the Fox Broadcasting Company.", "finish[SUPPORTS]", None)]),
    (FEVER_GOAL.format(c="Stranger Things is set in Bloomington, Indiana."), FEVER_OBS0, [
        ("I should search for Stranger Things, and see if it is set in Bloomington, Indiana.", "search[Stranger Things]",
         "[Page: Stranger Things]\nStranger Things is an American science fiction horror drama television series created by the Duffer Brothers. Set in the "
         "1980s, primarily in the fictional town of Hawkins, Indiana, the series centers on a number of mysteries and supernatural events occurring around "
         "the town and their impact on an ensemble of child and adult characters."),
        ("The observation says that it is set in a \"fictional town of Hawkins, Indiana\", so it is not set in Bloomington.", "finish[REFUTES]", None)]),
    (FEVER_GOAL.format(c="Beautiful reached number two on the Billboard Hot 100 in 2003."), FEVER_OBS0, [
        ("I need to search the song Beautiful and find if it reached number two on the Billboard Hot 100 in 2003.", "search[Beautiful]",
         "Could not find [Beautiful]. Similar: [Beautiful, Beautiful, Beautiful, A Beautiful Mind (film), Beautiful (Christina Aguilera song), Life Is Beautiful]."),
        ("From suggestions, I should search \"Beautiful (Christina Aguilera song)\" to find the song.", "search[Beautiful (Christina Aguilera song)]",
         "[Page: Beautiful (Christina Aguilera song)]\n\"Beautiful\" is a song recorded by American singer Christina Aguilera for her fourth studio album, Stripped (2002)."),
        ("It does not mention Billboard, so I need to look up \"Billboard Hot 100\" to find if it reached number two on it in 2003.", "lookup[Billboard Hot 100]",
         "(Result 1 / 3) The song peaked at number two on the Billboard Hot 100 in the United States, where it was certified Gold for 500,000 units shipped."),
        ("It only says the song peaked at number two on the Billboard Hot 100, but not if it was in 2003. I am not sure if this claim is true or not.",
         "finish[NOT ENOUGH INFO]", None)]),
]

TQ_OBS0 = "You can use the tools listed in the valid actions; finish with Finish[<answer>]."
FLIGHT_COLS = ("FlightDate, Airline, Origin, Dest, Cancelled, Diverted, CRSDepTime, DepTime, DepDelayMinutes, DepDelay, ArrTime, ArrDelayMinutes, AirTime, "
               "CRSElapsedTime, ActualElapsedTime, Distance, Year, Quarter, Month, DayofMonth, DayOfWeek, Marketing_Airline_Network, IATA_Code_Marketing_Airline, "
               "Flight_Number_Marketing_Airline, Operating_Airline, Tail_Number, OriginCityName, DestCityName, DepDel15, TaxiOut, WheelsOff, WheelsOn, TaxiIn, "
               "CRSArrTime, ArrDelay, ArrDel15, DistanceGroup")
TOOLQA_EX = [
    ("Question: How many extra minutes did the DL1575 flight take from ATL to MCO on 2022-01-12?", TQ_OBS0, [
        ("This is a question related to flights. We need to load the flights database.", "LoadDB[flights]",
         f"We have successfully loaded the flights database, including the following columns: {FLIGHT_COLS}."),
        ("We need to filter the information related to the query.", "FilterDB[Flight_Number_Marketing_Airline=1575, FlightDate=2022-01-12, Origin=ATL, Dest=MCO]",
         "We have successfully filtered the data (1 row)."),
        ("We then need to know the departure delayed time.", "GetValue[DepDelay]", "-7.0"),
        ("We then need to know the arrival delayed time.", "GetValue[ArrDelay]", "-17.0"),
        ("To compute the extra minutes, we subtract the departure delay from the arrival delay.", "Calculate[(-17)-(-7)]", "-10"),
        ("After calculation, we know that the answer is -10.", "Finish[-10]", None)]),
    ("Question: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?", TQ_OBS0, [
        ("Maybe I can write a python program to solve this problem.", "PythonInterpreter[golf_balls_initial = 58; lost = 23 + 2; ans = golf_balls_initial - lost]", "33"),
        ("After execution of the Python code, we know that the answer is 33.", "Finish[33]", None)]),
    ("Question: What is the corresponding Mean_IoU score of the FRRN method on Cityscapes dataset for Semantic_Segmentation task?", TQ_OBS0, [
        ("The question asks for a performance number of the FRRN method; we need to retrieve useful information from the scirex corpus.",
         "RetrieveScirex[Mean_IoU score of the FRRN method on Cityscapes dataset for Semantic_Segmentation task]",
         "section : Abstract Semantic image segmentation is an essential component of modern autonomous driving systems ... Without additional processing steps "
         "and without pretraining , our approach achieves an intersection - over - union score of 71.8 % on the Cityscapes dataset ."),
        ("As the approach achieves an intersection - over - union score of 71.8 % on the Cityscapes dataset, the answer should be 71.8%.", "Finish[71.8%]", None)]),
    ("Question: How many collaborators does Chao Zhang have in the DBLP graph?", TQ_OBS0, [
        ("The question asks for the number of collaborators of a person; we need to load the DBLP graph.", "LoadGraph[dblp]",
         "DBLP data is loaded, including two graphs: AuthorNet and PaperNet."),
        ("We need to check the neighbouring nodes of this person in the AuthorNet.", "NeighbourCheck[AuthorNet, Chao Zhang]",
         "['YUHUI YUAN', 'Rao Fu', 'Lang Huang', 'Weihong Lin', 'X Chen', 'Jingdong Wang']"),
        ("The number of collaborators of Chao Zhang is 6.", "Finish[6]", None)]),
    ("Question: What was the trading volume of coffee on 2000-01-14?", TQ_OBS0, [
        ("Maybe I can write a SQL query to solve this problem.", "SQLInterpreter[SELECT Volume FROM coffee.coffee_data WHERE Date = '2000-01-14']", "Volume: 10115"),
        ("The volume of coffee on 2000-01-14 is 10115.", "Finish[10115]", None)]),
]


HQ_OBS0 = "You can use search[entity], lookup[keyword] and finish[answer]."
HOTPOT_EX = [
    ("Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?", HQ_OBS0, [
        ("I need to search Colorado orogeny, find the area that the eastern sector of the Colorado orogeny extends into, then find the elevation range of the area.",
         "search[Colorado orogeny]", "[Page: Colorado orogeny]\nThe Colorado orogeny was an episode of mountain building (an orogeny) in Colorado and surrounding areas."),
        ("It does not mention the eastern sector. So I need to look up eastern sector.", "lookup[eastern sector]",
         "(Result 1 / 1) The eastern sector extends into the High Plains and is called the Central Plains orogeny."),
        ("The eastern sector of Colorado orogeny extends into the High Plains. So I need to search High Plains and find its elevation range.",
         "search[High Plains]", "Could not find [High Plains]. Similar: [High Plains (United States), High Plains Drifter, High Plains Reader, Great Plains, Llano Estacado]."),
        ("I need to instead search High Plains (United States).", "search[High Plains (United States)]",
         "[Page: High Plains (United States)]\nThe High Plains are a subregion of the Great Plains. From east to west, the High Plains rise in elevation from around 1,800 to 7,000 ft (550 to 2,130 m)."),
        ("High Plains rise in elevation from around 1,800 to 7,000 ft, so the answer is 1,800 to 7,000 ft.", "finish[1,800 to 7,000 ft]", None)]),
    ("Question: Musician and satirist Allie Goertz wrote a song about the \"The Simpsons\" character Milhouse, who Matt Groening named after who?", HQ_OBS0, [
        ("The question simplifies to \"The Simpsons\" character Milhouse is named after who. I only need to search Milhouse and find who it is named after.",
         "search[Milhouse]", "[Page: Milhouse Van Houten]\nMilhouse Mussolini Van Houten is a recurring character in the Fox animated television series The Simpsons voiced by Pamela Hayden and created by Matt Groening."),
        ("The paragraph does not tell who Milhouse is named after, maybe I can look up \"named after\".", "lookup[named after]",
         "(Result 1 / 1) Milhouse was named after U.S. president Richard Nixon, whose middle name was Milhous."),
        ("Milhouse was named after U.S. president Richard Nixon, so the answer is Richard Nixon.", "finish[Richard Nixon]", None)]),
    ("Question: Which documentary is about Finnish rock groups, Adam Clayton Powell or The Saimaa Gesture?", HQ_OBS0, [
        ("I need to search Adam Clayton Powell and The Saimaa Gesture, and find which documentary is about Finnish rock groups.",
         "search[Adam Clayton Powell]", "Could not find [Adam Clayton Powell]. Similar: [Adam Clayton Powell III, Seventh Avenue (Manhattan), Adam Clayton Powell Jr. State Office Building, Isabel Washington Powell, Adam Clayton Powell (film)]."),
        ("To find the documentary, I can search Adam Clayton Powell (film).", "search[Adam Clayton Powell (film)]",
         "[Page: Adam Clayton Powell (film)]\nAdam Clayton Powell is a 1989 American documentary film directed by Richard Kilberg. The film is about the rise and fall of influential African-American politician Adam Clayton Powell Jr."),
        ("Adam Clayton Powell (film) is a documentary about an African-American politician, not Finnish rock groups. So the documentary about Finnish rock groups must instead be The Saimaa Gesture.",
         "finish[The Saimaa Gesture]", None)]),
    ("Question: What profession does Nicholas Ray and Elia Kazan have in common?", HQ_OBS0, [
        ("I need to search Nicholas Ray and Elia Kazan, find their professions, then find the profession they have in common.", "search[Nicholas Ray]",
         "[Page: Nicholas Ray]\nNicholas Ray (born Raymond Nicholas Kienzle Jr., August 7, 1911 - June 16, 1979) was an American film director, screenwriter, and actor best known for the 1955 film Rebel Without a Cause."),
        ("Professions of Nicholas Ray are director, screenwriter, and actor. I need to search Elia Kazan next and find his professions.", "search[Elia Kazan]",
         "[Page: Elia Kazan]\nElia Kazan was an American film and theatre director, producer, screenwriter and actor."),
        ("Professions of Elia Kazan are director, producer, screenwriter, and actor. So profession Nicholas Ray and Elia Kazan have in common is director, screenwriter, and actor.",
         "finish[director, screenwriter, actor]", None)]),
]


def _render(exs):
    return "\n\n".join(f"Example {i + 1}:\n" + P.render_transcript(g, o, steps) for i, (g, o, steps) in enumerate(exs))


EXEMPLARS = {"fever": _render(FEVER_EX), "toolqa": _render(TOOLQA_EX), "hotpotqa": _render(HOTPOT_EX)}
