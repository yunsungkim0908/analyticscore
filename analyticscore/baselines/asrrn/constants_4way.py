import torch

SEP_TOKEN = "[SEP]"
CLS_TOKEN = "[CLS]"
# debug
# TRAIN_FILE_PATH = ['../../data/Col-STAT/debug.csv']
# TEST_FILE_PATH = ['../../data/Col-STAT/debug_test_set.csv']


TRAIN_FILE_PATH = ["4way/train_4way.csv"]
TEST_FILE_PATH = ["4way/test_4way.csv"]
param = dict(
    train_id="AsRNN-4way-ASAP",
    # model_name="/home/nlp/shared/models/huggingface/bert-base-uncased",
    model_name="bert-base-uncased",
    random_seed=23,
    batch_size=1,
    lr=1e-5,  # 1e-5
    epochs=23,
    lr_gamma=0.1,
    lr_step=15,
    max_length=128,
    validation_split=0.2,
    weight_decay=0.0001,
    max_norm=1.0,
    WARMUP_STEPS=0.2,  # 0.05
    GRADIENT_ACCUMULATION_STEPS=1,
    pre_step=5,
    # model
    hidden_dim=768,
    message_dim=128,
    hidden_dropout_prob=0.2,
    num_labels=4,
    # Graph
    n_steps=2,
    n_nodes=18,
    # contrastive learning
    Lambda=0.01,
    temp=1,
    norm=1,
)

# wandb config
PROJECT_NAME = "asrrn"
ENTITY = "YOUR ACCOUNT"
config_dictionary = dict(
    # yaml=my_yaml_file,
    params=param,
)

# create message mask
n_nodes = param["n_nodes"]
hidden_dim = param["hidden_dim"]
message_dim = param["message_dim"]
mask = torch.zeros(n_nodes + 1, n_nodes + 1, message_dim)
one = torch.ones(message_dim)
# #0 supernode that connected to everyone
mask[0][4], mask[0][3], mask[0][2], mask[0][1] = one, one, one, one
mask[0][5], mask[0][6], mask[0][7], mask[0][8], mask[0][9] = one, one, one, one, one
mask[0][10], mask[0][11], mask[0][12], mask[0][13], mask[0][14] = one, one, one, one, one
mask[0][15], mask[0][16], mask[0][17], mask[0][18] = one, one, one, one
# #1: question node connected to the supernode
mask[1][0] = one
# #2, #3: 6 reference answer nodes that connect to supernode and question node #1
# correct
mask[2][0], mask[2][1] = one, one
mask[3][0], mask[3][1] = one, one
mask[4][0], mask[4][1] = one, one
mask[5][0], mask[5][1] = one, one
# pcorrect
mask[6][0], mask[6][1] = one, one
mask[7][0], mask[7][1] = one, one
mask[8][0], mask[8][1] = one, one
mask[9][0], mask[9][1] = one, one
# incorrect
mask[10][0], mask[10][1] = one, one
mask[11][0], mask[11][1] = one, one
mask[12][0], mask[12][1] = one, one
mask[13][0], mask[13][1] = one, one
# even more incorrect
mask[14][0], mask[14][1] = one, one
mask[15][0], mask[15][1] = one, one
mask[16][0], mask[16][1] = one, one
mask[17][0], mask[17][1] = one, one
# #14: a student answer node that connect to supernode and reference answers
mask[18][0] = one
mask[18][2], mask[18][3], mask[18][4], mask[18][5] = one, one, one, one
mask[18][6], mask[18][7], mask[18][8], mask[18][9] = one, one, one, one
mask[18][10], mask[18][11], mask[18][12], mask[18][13] = one, one, one, one
mask[18][14], mask[18][15], mask[18][16], mask[18][17] = one, one, one, one

asap_data = {
    "correct_ref_dict": {
        "q1": [
            "In order to replicate the experiment you would need to know: ^p  1. How much vinegar to put in each container ^p  2. How much water to use when you rinse each sample use distilled water/ temperature of water as well ^p  3. What temperature to put the samples to sit at when drying. ^p  4. How big the containers are ^p  5. What environment is the experiment taking place in? Hot, warm, freezing, wet etc.",
            "To tell the amount vinger you pour into the container, the size of the container, Ho long you rinse the sample off with distilled water. How many times you repeat each sample to get down to a writer mass.",
            "In this procedure, the group should also add information of the exact amount of vinegar used, the measurements of how much of the sample were put into each container, the temperature control of the area you put them in and lose what kind of containers they used. All this information is needed to replicate the experiment.",
            "You need to know how much vinegar to put in each container, what and of container to use and whether to react the samples or not."
        ],
        "q2": [
            "A. In conclusion we found that plastic type B had the most stretchability, it stretched out the most both trials and that plastic type A was less stretchable. ^p B. Two ways the students can improve there experiment design is to do three more so the experiment can be more valid and 2 they should identify how much weight they put on the clamp.",
            "Plastic",
            "a. Based on only the data shown one can conclude that plastic the most stretchability out of all the plastic tested because it stretched the most during the experiment one can also assume that plastic type A has the least stretchability because it stretched the least during the experiment. One way that the experimental design could have been improved, is to have controlled the original lengths of all the plastics and make them equal. Another way to have improved the experimental design is to have included the exact weight that was being applied to the plastic.",
            "(a) Based on the students data, I can conclude that plastic type B was the most stretchable. This is because it was stretched more than the other plastic after 5 minutes in both trials for example, plastic B stretched 22 mm in the first trial but plastic D the next most stretchable only stretched 20 mm. The students could have improved the experiment adding more trials. This would make their experiment more accurate because they will have more both to use their by. They should have also tell how many weights to add at a time, so that they, and whoever else does this experiment remains constant."
        ],
        "q5": [
            "After mRNA leaves the nucleus, it goes out into the cytoplasm on a ribosome. The ribosome attaches and reads until it sees the codon AUG. Once it sees this codon, it starts pairing the bases with complementary anticodons on the tRNA. The tRNA brings amino acids that link together to form a protein. This process terminates at a stop codon.",
            "1-the mRNA travels to a ribosome 2-The codons on the mRNA signal for an amino acid3-Translation-tRNA match up an amino acid to each codon on the mRNA starting with the start codon4-termination-the amino acids are matched up with the codons on the mRNA until the stop codon is reached, which signals the end of translation",
            "First, the mRNA leaves the nucleus and a ribosome attatches to it. Second, the ribosome reads every three nucleotide sequence, or codon, and calls for a tRNA molecule that has an anticodon to compliment the codon. Third, after this process is repeated, the amino acids on the tRNA molecules form peptide bonds with each other, forming a protein. Finally, after the mRNA is translated until a stop codon, the protein is released and used in the cell as needed.",
            "Four major steps involved in protein synthesis are as follows, mRNA enters a ribosome. Then, tRNA delivers amino acids to the ribosome. The mRNA codon matches with the tRNA anti-codon. Also, the amino acids are joined by a condensation reaction. This process is repeated until a stop code is reached."
        ],
        "q6": [
            "Three processes used by cells to move substances across the membrane are Osmosis, Diffusion, and Active Transport. Active transport uses energy to move substances from a low concentration to a high concentration. Diffusion carries substances from a high concentration to a low concentration. Also Osmosis takes water only and moves it from a high concentration to a low concentration.",
            "Osmosis is the passing of water through the cell membrane. Through osmosis, water can freely pass through the membrane. Diffusion is the passive transport of substances through the cell membrane. In passive transport, substances can freely pass through the membrane without requiring energy from ATP.Active transport is the passing of substances through the cell membrane through transport systems. These require ATP for energy to pass the substances through the membrane.",
            "Osmosis is when water is passing through the cell. Active transport is when the cell requires energy to move a substance throgh a membrane. Passive transport is whe a substance does not require the use of energy to be moved out of the cell.",
            "Facultative diffusion- Particles moving through the protein channels from hig to low concentrationDiffusion- something moving through a cell membrane from high to low concentrationosmosis- water moving through a cell membrane from high concentration to low concentration"
        ]
    },
    "part_ref_dict": {
        "q1": [
            "To replicate the experiment, you would need to know how much of the sample to put in each container, where they stored the containers for 24 hours, and where they put each sample when they removed them from the containers and rinsed them with distilled water and let the sit and dry for 30 minutes.",
            "You need to know how much vinegar to add to the containers. You need to know what kind of container and you also need to know how to measure the samples.",
            "Some additional information you would need in order to replicate the experiment are the amount of vinegar put in each container. You need to know what the four different samples are and you need to know what unit to use when measuring the mass of the samples.",
            "The group would need say what the four samples are in the procedure. They need to tell you how much vinegar to pour in each container. The group also does not tell you how to way each sample's mass."
        ],
        "q2": [
            "According to the students data, plastic type B seemed to stretch the most among the other plastic types, as it stretched 23 mm after that 2. Plastic type A stretched only 12mm, therefore it stretched the least. Plastic types C reached 13mm and plastic type D reached 20mm. B) Two ways in which students could have improved their experiment is by stating exactly how many weights one should add to the clamp, and use a control to improve the valiaty of the results.",
            "The conclusion can be made that the plastic type B has the greatest stretchability because in both trials, is stretched the greatest number of mm in comparison to the other 3 plastic types. the student should have conducted at least 1 more trial to validate the experiment since 3 trials are necessary. For a valid experiment would impact the stretchability more tests and constants would make the results more reliable.",
            "A) Based on the students data I can conclude that plastic type B had the highest amount of plastic stretched compared to the other. ^p B) Two ways students could of  improved this experiment is by dding  materials to make results more reliable . Also, they should of had a control veriable of just the plastic so you can see the results on how far it has stretched.",
            "According to the students data plastic type B is the strongest. Two ways the student could have improved the experiment design validity of the results were. By stating the length and type of each plastic . The student hover clarified the length of each btn p of plastic. Another thing, the student should have done is stated how much weight to hang off of each strip of plastic and if it was the same each time."
        ],
        "q5": [
            "1. The mRNA settles on the endoplasmic reticulum.2. The mRNA finds a match of tRNA.3. The two produce a chain of amino acids.4. The chain of amino acids create a protein.",
            "The mRNA comes to the ribosme where then the DNA is decoded by tRNA. The tRNA then tanslates the codons which then attaches the correct amino acid to the tRNA. Each of the segments have their own amino acid which they then all are bonded by peptide bonds to create a protein.",
            "The mRNA leaves the nucleus and enters the cytoplasm.  There, it attaches to a ribosome.  Attatched to the ribosome, rRNA comes and brings different codons for amino acids from the mRNA strand to the tRNA strand.  The ribosome moves down the tRNA strand.  The codons attach to the anticodons of the tRNA strand.  As this occurs, ribosomes are forming a strand that codes for the protein.  When the rRNA brings a stop codon, the process ends and the strand containing the protein brakes off to form the actual amino acid for the cell.",
            "1.  The DNA unzips and is copied to create mRNA which can then leave the nucleus because it is single stranded.2. After leaving the Nucleus, the mRNA travels to the cytoplasm and attaches to a ribosome.3. The Ribosome then attaches tRNA to the corresponding nucleotide sequences. The tRNA has amino acids attached to the end of it.4. After a second tRNA is attached, the aminoacids form a phosphate bond with eachother and the first tRNA is ejected to recieve another Amino acids. This step repeats until the protein is complete, the stop codon is reached, and a the last amino acid breaks from the last tRNA"
        ],
        "q6": [
            "Diffusion- when substances are moved from a high consintrasion to a lower consintratsion.Osmoius- when water moves through the cell membrane.",
            "Cells use osmosis, active transport, and facilitated transport to control the movement of substances across the cell membrane. Osmosis occurs when water and other materials move from an area of high concentration to an area of low concentration. Active transport occurs when materials are brought into and out of the cell using the cell's energy. Facilitated transport occurs when materials are brought into and out of the cell using a mixture of energy from the cell and energy from the products.",
            "Active transport is where the cell uses energy to move the substances.Passive Transport is where the cell does not use energy to move the substances.Diffusion is where cells release energy",
            "Endocytosis. Endocytosis is when the cell uses a vesical to transport large substances into the cell. Exocytosis. Exocytosis is when the cell uses a vesical to tranport large out of a cell.Ion channels. Ion channels only let certain molecules into the cell."
        ]
    },
    "in_ref_dict": {
        "q1": [
            "In order to replicate this experiment, you should know how much of each sample you were supposed to start with, what you were trying to determine from this experiment and you should know how the containers were kept room temperature outside etc.",
            "The additional information that you would need in order to replicate the experiment, is the amount of vinegar that you need to pour in the containers, how much of the sample that you will use and what will you use to determine the mass of the sample.",
            "They needed to add what the samples were how the mass should be determined,they need to tell you to table the containers, and you need to record tour data.",
            "In order to replicate the experiment you would need the amount of vinegar you use, for amount of marble,limestone and wood ,water you could use and has to determine the mass of the material."
        ],
        "q2": [
            "Plastic type B was the stretchiest plastic type. It listatcched a total of 45 mm plastic type D was second it stretched  a total of 40 mm plastic C was the 3rd stretchiest it stretched a total of 27 mm and plastic A was the least stretched it stretched a total of 22 mm.",
            "a) I conclude that plastic B has the highest tensile strength. B) They could have said how much weight to add. As well as add a different amount of weight for the second trial (preferrably a higher amount).",
            "One conclusion it can draw based on the student's data is that plastic type B is stretched much more (mm) than the other three types maintining the amount of 20 mm in both trials. Based on the data. Plastic type A is less flexible stretch 10mm in the first trial an 12 in the second trial. The student could have stated that they started out with unused plastics and record their initial stretch.",
            "A) Based on the data given, in the second trial, the plastics stretched more than the first. Also, plastic type B and D stretched the most in both trials. ^p B)Two ways the student could have improved their experimental design would be more specific with the procedure and try more trials to average out the results."
        ],
        "q5": [
            "1. The mRNA goes to a ribosome where protein synthesis will occur.2. The mRNA is read to produce anticodons.3. tRNA brings the anticodons to the ribosome. Each codon codes for a specific amino acid.4. The codons go together to form a polypeptide chain(the protein).",
            "The mRNA leaves the nucleus . the mRNA gets the information from the nucleus. The mRNA carries instructions from the nucleus for the amino acid chain. Then it goes to the ribosomes to find the amino acid to attach itself to. it continues the cycle until it ends up with a stop codon. then you have a protein",
            "the mrna goes to the ribosomes and the trna tranlates the mrnas mesage so the ribosomes can make protiens from the blueprints it get from the mrna",
            "its sent to the endoplasmic reticulum which sends it to the roughg version then to mitochondria then to ribosomes"
        ],
        "q6": [
            "Osmosis is the movement of water across the cell membrane. Transportation through the hols of a cell membrane is another. And the other is when they leave through lysosomes.",
            "Passive transport, which lets substances across the cell all the time.  Active transport, lets substances move across the cell as well, but active transport isn't used all the time.  Diffusion, which is the movement of higher concentrations to lower concentrations.",
            "Osmosis is the movement of water coming in or leaving the cell through the membrane. Diffusion is where the cell evens out the matter on the inside and outside of the cell.",
            "cells use diffusion to move liquids from one area to another. cells use a selective permeable membrane to allow certain materials to leave and enter the cell."
        ]
    },
    "irr_ref_dict": {
        "q1": [
            "3 pieces of information I would include to replicate ths procedure would be to pour less vinegar in each container, let samples sit and dry for 30 min and leave samples for 20 hours. I choose that to see if anything different would happen to the mass then what happened to it the first time they tried this experiment.",
            "You should in all procedures out in an actually experiments.",
            "I will need to know what's the purpose for this experiment, know the difference in mass for each sample, and I need to know an esimate of what they thought the starting and ending mass was.",
            "An additional information that i would need in order to replicate the experiment"
        ],
        "q2": [
            "The students conclusion was not much because there was many types of plastics to choose from. ^p The students could have improved the experiment if the student picked a certain type of plastic not any type. Other reason is that they not the weights in the same spot in trial 1 and trial 2.",
            "In conclusion what all of the plastic type (A,B,C,D) stretched at least a milimeter per trial. Two ways the student could have improved the experiment was to have a controlled sample for each type plastic before they were stretched and the student should have been more specific about  what type of plastic they used.",
            "From the data of this lab, I can infer that in the second trial plastic types A and B both stretched farther than they did in the first trial. And type C didn't stretch as much as if did in the first trial, and type D stretched evenly with what it stretched the first trial. Two ways they could have made this procedure better is by doing the experiment on the same surface, and by having the same person conducting the experiment in both trials.",
            "The students could of lable the chart better than the did. The could have one add more info to the procedure and state why they are doing this experiment for."
        ],
        "q5": [
            "TRNA RNA",
            "1. the protein gets carried to the necleus2. there the protein gets copied3. New dna is formed4. the protein is used for engergy",
            "anaphase, metaphase, telophase, prophase",
            "The mRNA leaves the nucleus.The mRNA goes to the tRNA and transcribes its information.The tRNA goes to a ribosome.The tRNA translates onto the rRNA and begins making proteins."
        ],
        "q6": [
            "movement, repridouction, respirtaion",
            "The cell uses mitochondria on the cell membrane to move substances across. Also, the cell membrane can control what substances goes in and out, and it can block out certain substances. Lastly, the cell could use flagella to help move the substances also.",
            "Three processes are:1. mitochondrian- 2. lysosomes-3.",
            "diffusion, osmosis, active transport"
        ]
    },
    "q_context_dict": {
        "q1": "",
        "q2": "",
        "q5": "mRNA exits the nucleus and travels to the ribosome or rough ER, where it is read in codons. tRNA with complementary anticodons brings amino acids, which are linked together starting at a START codon and continue until a STOP codon is reached, forming a protein.",
        "q6": "The cell membrane controls movement of substances through selective permeability. Substances can move passively (without energy) via diffusion, osmosis (water), or facilitated diffusion (through membrane pathways). Active transport requires energy to move substances against the concentration gradient, often using pumps like sodium-potassium pumps. Large molecules move through membrane-assisted transport, including exocytosis (out), endocytosis (in), phagocytosis (solids), and pinocytosis (liquids). Protein channels also help specific substances cross the membrane."
    },
    "q_text_dict": {
        "q1": "A group of students wrote the following procedure for their investigation.\nProcedure:\n1. Determine the mass of four different samples.\n2. Pour vinegar in each of four separate, but identical, containers.\n3. Place a sample of one material into one container and label. Repeat with remaining samples, placing a single sample into a single container.\n4. After 24 hours, remove the samples from the containers and rinse each sample with distilled water.\n5. Allow the samples to sit and dry for 30 minutes.\n6. Determine the mass of each sample.\nThe students’ data are recorded below.\nSample: Marble\nStarting Mass (g): 9.8\nEnding Mass (g): 9.4\nDifference in Mass (g): -0.4\nSample: Limestone\nStarting Mass (g): 10.4\nEnding Mass (g): 9.1\nDifference in Mass (g): -1.3\nSample: Wood\nStarting Mass (g): 11.2\nEnding Mass (g): 11.2\nDifference in Mass (g): 0.0\nSample: Plastic\nStarting Mass (g): 7.2\nEnding Mass (g): 7.1\nDifference in Mass (g): -0.1 \n After reading the group’s procedure, describe what additional information you would need in order to replicate the experiment. Make sure to include at least three pieces of information.",
        "q2": "Prompt—Polymer Investigation\nA student performed the following investigation to test four different polymer plastics for stretchability.\nProcedure:\n1. Take a sample of one type of plastic, and measure its length.\n2. Tape the top edge of the plastic sample to a table so that it is hanging freely down the side of the table.\n3. Attach a clamp to the bottom edge of the plastic sample.\n4. Add weights to the clamp and allow them to hang for five minutes.\n5. Remove the weights and clamp, and measure the length of the plastic types.\n6. Repeat the procedure exactly for the remaining three plastic samples.\n7. Perform a second trial (T2) exactly like the first trial (T1).\nThe student recorded the following data from the investigation.\nPlastic Type: A\nT1 (mm): 10\nT2 (mm): 12\nPlastic Type: B\nT1 (mm): 22\nT2 (mm): 23\nPlastic Type: C\nT1 (mm): 14. A) Draw a conclusion based on the student’s data. B) Describe two ways the student could have improved the experimental design and/or validity of the results.",
        "q5": "Starting with mRNA leaving the nucleus, list and describe four major steps involved in protein synthesis.",
        "q6": "List and describe three processes used by cells to control the movement of substances across the cell membrane."
    }
}
# asap_data = {
#     "correct_ref_dict": {
#         "q1": [
#             "The additional information that I would need is how much vinegar do you put in the containers, what are the four samples to put something over the containers, and what are steps of the samples.",
#             "In order to replicate the experiment you would need to know how much vinegar to pour into each container. You would need to know how long to rinse each sample with distilled water and using how much water. You would also need to know how they determined the masses of the samples both in the beginning and end of the experiment, and they exact size of the containers that the samples are being placed in.",
#             "In order to replicate the experiment you would need to know: ^p  1. How much vinegar to put in each container ^p  2. How much water to use when you rinse each sample use distilled water/ temperature of water as well ^p  3. What temperature to put the samples to sit at when drying. ^p  4. How big the containers are ^p  5. What environment is the experiment taking place in? Hot, warm, freezing, wet etc.",
#             "In this procedure, the group should also add information of the exact amount of vinegar used, the measurements of how much of the sample were put into each container, the temperature control of the area you put them in and lose what kind of containers they used. All this information is needed to replicate the experiment."
#         ],
#         "q2": [
#             "A) A conclusion that I can draw from the student's data is that plastic type B stretched the most. I know this is accurate because during the second trial it come to be about the same. ^p B) To ways the student could have improved the experiment are ^p 1) He/she should have added how much each weighed and 2) He/she should have put the lengths of the plastics before they were stretched in her data.",
#             "According to the student's data plastic types B seems to be the most stretchable and plastic type A seems to be the most durable. I think they should have done a third trial and specified a certain weight amount.",
#             "From the student's experiment I can conclude that plastic type B was able to stretch the most while plastic type A stretched the least. However, these students need to improve their experimental design. Two ways that is possible would be to give definite and constant stretching results for each sample as well as defining how much weight should be used and where the clamp should be placed exactly. This would definitely improve the validity of their results.",
#             "a) My conclusion is that plastic B was the most stretchable plastic. It stretched out between 22-23 mm in the two trials. ^p b) The student could have stated how many weights he/she added. He/she also could have recorded the original lengths of each of the plastics he/she was measuring."
#         ],
#         "q5": [
#             "The mRNA enters the ribosome.Start codon enters P site, second codon at A site.tRNA adds a amino acid to the codon at the P site and A site.The P site codon breaks apart and the codon at the A site takes its place and the process continues until you hit a stop codon, the chain of amino acids creates a protein.",
#             "First, the mRNA leaves the nucleus and a ribosome attatches to it. Second, the ribosome reads every three nucleotide sequence, or codon, and calls for a tRNA molecule that has an anticodon to compliment the codon. Third, after this process is repeated, the amino acids on the tRNA molecules form peptide bonds with each other, forming a protein. Finally, after the mRNA is translated until a stop codon, the protein is released and used in the cell as needed.",
#             "After the mRNA leave the nucleus, there are four other major steps involved in protein synthesis. First, a tRNA attaches to the strand of mRNA. The first codon of nucleotide bases on the mRNA match the codon on the tRNA. The tRNA codes for an amino acid. Next, another tRNA connects to the next codon, bringing in another amino acid. The first tRNA floats away, leaving the amino acid behind. The amino acids bond. This continues, creating a strand of amino acids, until a stop codon is reached. Then the chain of amino acids is released.",
#             "After mRNA leaves the nucleus, it enters into the cytoplasm, where it docks at a ribosome made of rRNA. Next, tRNA reads the codons and using its anticodons goes out into the cytoplasm to pick up the amino acid that corresponds. It then travels back to the mRNA and connects its amino acid with the one previously set before it. Once the tRNA reaches the stop codon, the polypeptide chain is released and a protein has formed."
#         ],
#         "q6": [
#             "Osmosis is when water is passing through the cell. Active transport is when the cell requires energy to move a substance throgh a membrane. Passive transport is whe a substance does not require the use of energy to be moved out of the cell.",
#             "Three processes used by cells to control the movement of substances across the cell membrane are diffusion, osmosis, and active transport. Diffusion is the process of substances moving across a membrane from a high concentration to a low concentration, or with the concentration gradient. Osmosis is the same process as diffusion but uses water instead of particles. Active transportation is the process of substance moving through a membrane against the concentration gradient, or from low to high concentration.",
#             "difussion- movement of substance across the cell membrane without using energyactive transport- movement of a substance across the cell membrane using energyosmosis- water diffusion",
#             "Cells use many types of transport to move substances across the cell membrane. Active Transport is a process used where the cell uses energy and transport proteins to move substances in and out of the cell. Osmosis diffuses water molecules into the cell across the cell membrane. And finally, passive transport requires no energy and moves with the concentration gradient to move substances across the cell membrane via transport proteins."
#         ]
#     },
#     "part_ref_dict": {
#         "q1": [
#             "Some additional information you would need in order to replicate the experiment are the amount of vinegar put in each container. You need to know what the four different samples are and you need to know what unit to use when measuring the mass of the samples.",
#             "If I was to replicate the experiment I would need to know how to get the mass of each sample material. I would also need to know how much vinegar you need and I need  to know the size of the cups they are using.",
#             "In the procedures the group should have told wat the 4 different samples where, also could add a control for this experiment. They also should have determined and shown how much vinegar was being added.",
#             "You need to know how much vinegar to add to the containers. You need to know what kind of container and you also need to know how to measure the samples."
#         ],
#         "q2": [
#             "Plastic type A was the least stretchable. It only stretched 10-12mm. Plastic type B was the plastic with the greatest stretchability. It stretched 22-23mm. The two trials confirm this result. The students could improve their data by specifying the amount of weight for each stretch should be the same. Also, this test tests how the plastics recover after being stretched, not how far they stretch. If they wanted to test how far each stretches they should measure it with the weight attached.",
#             "According to the students data, plastic type B seemed to stretch the most among the other plastic types, as it stretched 23 mm after that 2. Plastic type A stretched only 12mm, therefore it stretched the least. Plastic types C reached 13mm and plastic type D reached 20mm. B) Two ways in which students could have improved their experiment is by stating exactly how many weights one should add to the clamp, and use a control to improve the valiaty of the results.",
#             "According to the students data plastic type B is the strongest. Two ways the student could have improved the experiment design validity of the results were. By stating the length and type of each plastic . The student hover clarified the length of each btn p of plastic. Another thing, the student should have done is stated how much weight to hang off of each strip of plastic and if it was the same each time.",
#             "A) Based on the students data I can conclude that plastic type B had the highest amount of plastic stretched compared to the other. ^p B) Two ways students could of  improved this experiment is by dding  materials to make results more reliable . Also, they should of had a control veriable of just the plastic so you can see the results on how far it has stretched."
#         ],
#         "q5": [
#             "When mRNA, also known as the messanger RNA, leaves the nucleous and attaches onto an rRNA, ribosome, the rRNA matches the mRNA to a tRNA.  The ribosome takes three mRNA at a time and docks them untill the tRNA comes with the match and each match has a code.  The code AUG means to start that way the body knows when to start protein synthesis.",
#             "1. The mRNA goes into the cytoplasm and finds a ribosmome .2. The mRNA has the code and the tRNA gets this code, and finds the amino acid that matches this code. 3. The rRNA acts as a holding device while this is going on. 4. The tRNA brings back the amino acid to the ribosome where the protein is made because amino acids are the monomer of proteins.",
#             "First, mRNA leaves the nucleus. Then, the mRNA enters a ribosome. The ribosome then reads the mRNA sequence and sends for tRNA, which brings a codon pairing with the one shown in the mRNA as well as an amino acid. This repeats, with the amino acids joining together, eventually making a protein.",
#             "codons are made on the rna strand.the codons are tranferred to amino acids.the amino acids make proteins.the stop codon is used to stop the production of more amino acids."
#         ],
#         "q6": [
#             "Processe One: Processe one is active transport; this requires energy.Processe Two: Processe two is passive transport; this does not require energy.Processe Three: Processe three is no movement.",
#             "One process used by cells to contol movement is osmosis. Osmosis is the controlled amount of water that goes through the membrane of the cell. Another process is diffusion. Diffusion is the process by which substances move accross the membrane. This monitors the substances that go through the semi-permeable membrane. Only some substances can leave and only some may enter. The third process is the permeability of the cell. The cell is semi-permeable so it will only let in some of the substances that try to enter the cell.",
#             "Osmosis is movement of water across a selectively permiable membrane.Diffusion requires none of the cells energy to move substances through the cells membrane.Active transport requires the cells energy to move substances through the cell's membrane by using things such as protein channels.",
#             "One way of moving substances across the cell membrane is through Active Transport. Active Trasport uses energy to force substances out of the membrane. Passive Transport also moves substances out of the membrane, but it does not require energy. Diffusion is another way of transporting substances."
#         ]
#     },
#     "in_ref_dict": {
#         "q1": [
#             "After reading the group' procedure I did not know how much vinegar they would be pouring into the containers. This group also did not state the starting time at which they added the vinegar. This group also did not state the reason the data, they just said to determine it.",
#             "After reading the group's procedure it states that you first need to determine the mass of the four different samples, then pour vinegar in a container and after 24 hours remove the samples from the containers and rinse each with distilled water. In order to replicate this experiment, I would have to know how much vinegar should be added to each container with the samples.",
#             "Additional information that would be needed top replicate the experiment is the type of different samples. I would also need to tell us how much vineger to put into cups. If they do not spesify, then the results may come out completly different. They should also determine how to mass the materials and what measurement they would use.",
#             "To replicate this experiment I would need to know how much vinegar to put in each sample. I would also need to know what the control of the experiment was so I could compare results of the samples. Lastly I would need to know if the experiment was completed."
#         ],
#         "q2": [
#             "3. For the conclusion the students could of put what kind of plastic they used. Also they could made the data table a little more details. ^p The students could have improved their experiment by baming some of the plastics,also they could of put the size of the weights.",
#             "a.) Based on the data it seems type is amount stretched is the same. The other plastic types stretched differently on both trials. ^p b.) The students could run more trials to get a good result and they could measure the plastic after they put the clamps on the plastic and before they put the weights on.",
#             "A) From the table shown you can conclude that plastic type B in this investigation could stretch the farthest meaning it is the strongest of all the dffent types because it stretched 22mm and 23mm. ^P B) 1) Could have said how much weight to start with each time putting diffent stress levels on the plastics. 2) Told how long to keep the weight on beforeadding on more because this could cause a change in strength or stretchability.",
#             "One conclusion it can draw based on the student's data is that plastic type B is stretched much more (mm) than the other three types maintining the amount of 20 mm in both trials. Based on the data. Plastic type A is less flexible stretch 10mm in the first trial an 12 in the second trial. The student could have stated that they started out with unused plastics and record their initial stretch."
#         ],
#         "q5": [
#             "First translation starts. Then the codons are made. Codons are matched up. Finaly RNA starts again.",
#             "1. The mRNA goes to a ribosome where protein synthesis will occur.2. The mRNA is read to produce anticodons.3. tRNA brings the anticodons to the ribosome. Each codon codes for a specific amino acid.4. The codons go together to form a polypeptide chain(the protein).",
#             "its sent to the endoplasmic reticulum which sends it to the roughg version then to mitochondria then to ribosomes",
#             "the mRNA leaves the nucleas and goes to tRNA which transfers the codons and anticodons then which gets translated into a sequence which produces amino acids and then in the sequence makes proteins."
#         ],
#         "q6": [
#             "Passive transport, which lets substances across the cell all the time.  Active transport, lets substances move across the cell as well, but active transport isn't used all the time.  Diffusion, which is the movement of higher concentrations to lower concentrations.",
#             "Osmosis is the movement of water coming in or leaving the cell through the membrane. Diffusion is where the cell evens out the matter on the inside and outside of the cell.",
#             "1. Selective Permiability - The cell lets in certain substances through the cell membrane.",
#             "Cells use the process called diffusion.  Diffusion is used to move the substances across the cell.Osmosis is used to move water across the cell. Translation occurs to move substances.  Transciption also moves the substances across the cell membrane."
#         ]
#     },
#     "irr_ref_dict": {
#         "q1": [
#             "A hypothesis was needed in this experiment. Also, the group should had told the reader what was happening, why the experiment was taking place. Also they should had repeated the steps at least three times to make sure the results where accurate.",
#             "The additional information you would need is the procedure.You would need the marble, limestone, wood and plastic, you also need the starting, ending and difference in mass.",
#             "Some additional information you need in order to replicate the experiment is more information how much time and hold in order to determine the mass of each sample. Also instead of containers use glass bottles.",
#             "In order to replicate this experiment I would need four of the different mass samples and also pour vinegar in each of the four separate, but identical containers and place a single sample into a single container for 24 hours and after that remove it and let it dry for 30 min and determine the mass of each sample."
#         ],
#         "q2": [
#             "Based on the data collected from the experiment you can conclude that plastic type D stretched the most. Validity: The students did two trials and their results from the second tool were very similar to the first trial. One way the student could of improved the experiment is adding more weight to see if they could of stretched further. Another way to improve the experiment is by using more then one type of plastic.",
#             "A. With the student's data you can tell that trials aren't that much different in the amount stretched. ^p B. Two ways the student could have improved the results was add less weight, another thing is let it hang longer.",
#             "The conclusion came out to be that the 2nd trial wasn't really that much at a difference between trial 1. Most of them was 2 or 1 difference. D stood the same.",
#             "In conclusion what all of the plastic type (A,B,C,D) stretched at least a milimeter per trial. Two ways the student could have improved the experiment was to have a controlled sample for each type plastic before they were stretched and the student should have been more specific about  what type of plastic they used."
#         ],
#         "q5": [
#             "anaphase, metaphase, telophase, prophase",
#             "tRNA     rRNAgRNAmRNA",
#             "The mRNA leaves the nucleus.The mRNA goes to the tRNA and transcribes its information.The tRNA goes to a ribosome.The tRNA translates onto the rRNA and begins making proteins.",
#             "The four major steps are the mRNA traveling around, the other organelles will work together, they will then try to do something that helps the cell, and then the protein will synthesize."
#         ],
#         "q6": [
#             "The cells help movement across the membrane by keeping stuff like bacteria out of the membrane and it always keep the cell in motion and using the membrane.",
#             "Three processes are:1. mitochondrian- 2. lysosomes-3.",
#             "movement, repridouction, respirtaion",
#             "Three processes used by cells to control the movement of substances across the cell membrane are being selectively or semi-permeable, osmosis, and diffusion."
#         ]
#     },
#     "q_context_dict": {
#         "q1": "",
#         "q2": "",
#         "q5": "mRNA exits the nucleus and travels to the ribosome or rough ER, where it is read in codons. tRNA with complementary anticodons brings amino acids, which are linked together starting at a START codon and continue until a STOP codon is reached, forming a protein.",
#         "q6": "The cell membrane controls movement of substances through selective permeability. Substances can move passively (without energy) via diffusion, osmosis (water), or facilitated diffusion (through membrane pathways). Active transport requires energy to move substances against the concentration gradient, often using pumps like sodium-potassium pumps. Large molecules move through membrane-assisted transport, including exocytosis (out), endocytosis (in), phagocytosis (solids), and pinocytosis (liquids). Protein channels also help specific substances cross the membrane."
#     },
#     "q_text_dict": {
#         "q1": "A group of students wrote the following procedure for their investigation.\nProcedure:\n1. Determine the mass of four different samples.\n2. Pour vinegar in each of four separate, but identical, containers.\n3. Place a sample of one material into one container and label. Repeat with remaining samples, placing a single sample into a single container.\n4. After 24 hours, remove the samples from the containers and rinse each sample with distilled water.\n5. Allow the samples to sit and dry for 30 minutes.\n6. Determine the mass of each sample.\nThe students’ data are recorded below.\nSample: Marble\nStarting Mass (g): 9.8\nEnding Mass (g): 9.4\nDifference in Mass (g): -0.4\nSample: Limestone\nStarting Mass (g): 10.4\nEnding Mass (g): 9.1\nDifference in Mass (g): -1.3\nSample: Wood\nStarting Mass (g): 11.2\nEnding Mass (g): 11.2\nDifference in Mass (g): 0.0\nSample: Plastic\nStarting Mass (g): 7.2\nEnding Mass (g): 7.1\nDifference in Mass (g): -0.1 \n After reading the group’s procedure, describe what additional information you would need in order to replicate the experiment. Make sure to include at least three pieces of information.",
#         "q2": "Prompt—Polymer Investigation\nA student performed the following investigation to test four different polymer plastics for stretchability.\nProcedure:\n1. Take a sample of one type of plastic, and measure its length.\n2. Tape the top edge of the plastic sample to a table so that it is hanging freely down the side of the table.\n3. Attach a clamp to the bottom edge of the plastic sample.\n4. Add weights to the clamp and allow them to hang for five minutes.\n5. Remove the weights and clamp, and measure the length of the plastic types.\n6. Repeat the procedure exactly for the remaining three plastic samples.\n7. Perform a second trial (T2) exactly like the first trial (T1).\nThe student recorded the following data from the investigation.\nPlastic Type: A\nT1 (mm): 10\nT2 (mm): 12\nPlastic Type: B\nT1 (mm): 22\nT2 (mm): 23\nPlastic Type: C\nT1 (mm): 14. A) Draw a conclusion based on the student’s data. B) Describe two ways the student could have improved the experimental design and/or validity of the results.",
#         "q5": "Starting with mRNA leaving the nucleus, list and describe four major steps involved in protein synthesis.",
#         "q6": "List and describe three processes used by cells to control the movement of substances across the cell membrane."
#     }
# }


# asap_data = {
#     "correct_ref_dict": {
#         "q1": [
#             "In order to replicate the experiment you would need to know how much vinegar to pour into each container. You would need to know how long to rinse each sample with distilled water and using how much water. You would also need to know how they determined the masses of the samples both in the beginning and end of the experiment, and they exact size of the containers that the samples are being placed in.",
#             "The additional information that I would need is how much vinegar do you put in the containers, what are the four samples to put something over the containers, and what are steps of the samples.",
#             "After reading the group's procedure I have determined they could add what 'four different samples' you are using during the experiment. The group should also be specific with the amount of vinegar that should be poured into each containers. The temperature at which the ''samples'' are to dry ifor 30 min should be regulated because if it is too hot or too cold the experiment could be ruined.",
#             "In order to replicate the experiment you would need to know: ^p  1. How much vinegar to put in each container ^p  2. How much water to use when you rinse each sample use distilled water/ temperature of water as well ^p  3. What temperature to put the samples to sit at when drying. ^p  4. How big the containers are ^p  5. What environment is the experiment taking place in? Hot, warm, freezing, wet etc."
#         ],
#         "q2": [
#             "A. In conclusion the plastic that stretched the most was plastic type B at 22 and 23mm. The plastic that stretched the least was plastic type A at 10 and 12mm. ^p B. One way to improve this experiment is to add constants like, how many weights and how much do they weigh. Also they should do another trial and then average out the results.",
#             "Plastic",
#             "A. In conclusion we found that plastic type B had the most stretchability, it stretched out the most both trials and that plastic type A was less stretchable. ^p B. Two ways the students can improve there experiment design is to do three more so the experiment can be more valid and 2 they should identify how much weight they put on the clamp.",
#             "A) A conclusion that I can draw from the student's data is that plastic type B stretched the most. I know this is accurate because during the second trial it come to be about the same. ^p B) To ways the student could have improved the experiment are ^p 1) He/she should have added how much each weighed and 2) He/she should have put the lengths of the plastics before they were stretched in her data."
#         ],
#         "q5": [
#             "1. mRNA floats to a ribosome (rRNA) in the cytoplasm and reads three bases (codon)2. tRNA matches up with proper amino acids and then pulls its amino acids to the ribosome and lines up its anitcodons with the codons3. RNA moves forward and realeases three bases at a time and the tRNA then realeases its amino acids and drifts away.4. The amino acids bond (peptide bond) and form a chain of amino acids which is now a protein. the protein then goes and does its job in the body.",
#             "After mRNA leaves the nucleus, after going through the process of trancription where the RNA polymerase unzip the strand into two identical halves, the mRNA goes to the ribosome. Translation occurs when tRNA makes a copy of the DNA segment and complementary base pairs are linked to the half of the mRNA strand. The complementary base pairs start to link onto the mRNA strand only when the start codon is identify and complemented. Then the tRNA brings amino acids and builds the amino acids onto the molecule making a protein chain. Finally the base pairs hit the stop codon and translation has completed the new mRNA strand.",
#             "After the mRNA leave the nucleus, there are four other major steps involved in protein synthesis. First, a tRNA attaches to the strand of mRNA. The first codon of nucleotide bases on the mRNA match the codon on the tRNA. The tRNA codes for an amino acid. Next, another tRNA connects to the next codon, bringing in another amino acid. The first tRNA floats away, leaving the amino acid behind. The amino acids bond. This continues, creating a strand of amino acids, until a stop codon is reached. Then the chain of amino acids is released.",
#             "First, the mRNA leaves the nucleus and a ribosome attatches to it. Second, the ribosome reads every three nucleotide sequence, or codon, and calls for a tRNA molecule that has an anticodon to compliment the codon. Third, after this process is repeated, the amino acids on the tRNA molecules form peptide bonds with each other, forming a protein. Finally, after the mRNA is translated until a stop codon, the protein is released and used in the cell as needed."
#         ],
#         "q6": [
#             "Cells use passive transport to help substances move across the cell membrane. The substances are going through diffusion and following their concentration gradient.Cells use active transport, also. During active transport, energy input is needed from ATP to move a substance against its concentration gradient.Cells use endocytosis and exocytosis to move things into and out of the cell. In exocytosis, vesicles fuse with the cell membrane and release their contents outside of the cell. In endocytosis, the cytoplasm moves inward and forms a vesicle around the incoming material.",
#             "1.Diffusion- when cells go from a more concentrated area to a less concentrated area.2. Facilitated Diffusion- when molecules can't move through the lipid bilayer and move through the protein channel instead3. Osmosis- the diffusion of water through a selectively permeable membrane",
#             "Three processes used by cells to control the movement of substances across the cell membrane are osmosis, facilitated diffusion and active transport. Osmosis is the diffusion of water across a semi-permiable membrane. Facilitated diffusion is the diffusion of a large molecule across a semi-permiable membrane that requires help, such as transport protiens. Active diffusion is the diffusion of a molecule that requires the use of energy.",
#             "Osmosis is when water is passing through the cell. Active transport is when the cell requires energy to move a substance throgh a membrane. Passive transport is whe a substance does not require the use of energy to be moved out of the cell."
#         ]
#     },
#     "part_ref_dict": {
#         "q1": [
#             "In order to replicate the acid rain experiment, you would need to know specifically what four samples are being tested, how much vinegar should be poured into each container and what kind of balance/scale should be used to determine the mass?",
#             "Some additional information you would need in order to replicate the experiment are the amount of vinegar put in each container. You need to know what the four different samples are and you need to know what unit to use when measuring the mass of the samples.",
#             "After reading the students experiment I would need to know what size containers, how much vinegar for each sample, the kind of sample, and the mass of the sample.",
#             "To replicate the experiment, you would need to know how much of the sample to put in each container, where they stored the containers for 24 hours, and where they put each sample when they removed them from the containers and rinsed them with distilled water and let the sit and dry for 30 minutes."
#         ],
#         "q2": [
#             "According to the students data, plastic type B seemed to stretch the most among the other plastic types, as it stretched 23 mm after that 2. Plastic type A stretched only 12mm, therefore it stretched the least. Plastic types C reached 13mm and plastic type D reached 20mm. B) Two ways in which students could have improved their experiment is by stating exactly how many weights one should add to the clamp, and use a control to improve the valiaty of the results.",
#             "The conclusion can be made that the plastic type B has the greatest stretchability because in both trials, is stretched the greatest number of mm in comparison to the other 3 plastic types. the student should have conducted at least 1 more trial to validate the experiment since 3 trials are necessary. For a valid experiment would impact the stretchability more tests and constants would make the results more reliable.",
#             "a) My conclusion according to the data would be that plastic B stretched the most. ^p B) Some ways the students could improve their experiment is if they said how much weights was on the plastics. Also they should of not have done the second trial exactly the same as the first cause there would be no difference so the data should be the same as the first because the second trial was supposed to be done exactly the same as the first.",
#             "WSR"
#         ],
#         "q5": [
#             "First, mRNA leaves the nucleus. Then, the mRNA enters a ribosome. The ribosome then reads the mRNA sequence and sends for tRNA, which brings a codon pairing with the one shown in the mRNA as well as an amino acid. This repeats, with the amino acids joining together, eventually making a protein.",
#             "1. The mRNA goes into the cytoplasm and finds a ribosmome .2. The mRNA has the code and the tRNA gets this code, and finds the amino acid that matches this code. 3. The rRNA acts as a holding device while this is going on. 4. The tRNA brings back the amino acid to the ribosome where the protein is made because amino acids are the monomer of proteins.",
#             "The first big step in protein synthesis is the mRNA leaving the nuclues through nuclear pores. The second big step is finding a ribsome to decode the mRNA. Next, tRNA moves in and adds the anti-codon to start making a protein. The anti-codons are joined by amino acids. To finish the process, a tRNA leaves and the ribosome moves down the mRNA to the next codon. A new tRNA brings a new anti-codon.",
#             "1.  The DNA unzips and is copied to create mRNA which can then leave the nucleus because it is single stranded.2. After leaving the Nucleus, the mRNA travels to the cytoplasm and attaches to a ribosome.3. The Ribosome then attaches tRNA to the corresponding nucleotide sequences. The tRNA has amino acids attached to the end of it.4. After a second tRNA is attached, the aminoacids form a phosphate bond with eachother and the first tRNA is ejected to recieve another Amino acids. This step repeats until the protein is complete, the stop codon is reached, and a the last amino acid breaks from the last tRNA"
#         ],
#         "q6": [
#             "Osmosis- The process by which water is moved from a high leel of concentration to a low one. This is used by the cell to keep a constant water level.Active Transport- This requires energy to be used by the cell to get materials into the cell. proteins help act as movers and there are other carbohydraye structures that recognize the materials when they arrive at the cellPassive Transport. This is when the cell does not require energy to move. Material just flow through the cells pores.",
#             "Active transport is where the cell uses energy to move the substances.Passive Transport is where the cell does not use energy to move the substances.Diffusion is where cells release energy",
#             "Cells use osmosis, active transport, and facilitated transport to control the movement of substances across the cell membrane. Osmosis occurs when water and other materials move from an area of high concentration to an area of low concentration. Active transport occurs when materials are brought into and out of the cell using the cell's energy. Facilitated transport occurs when materials are brought into and out of the cell using a mixture of energy from the cell and energy from the products.",
#             "Osmosis= the movement of water through a cellDiffusion= the movement of molecules through the cellPassive Transport= the movement of particles through a body without using energy"
#         ]
#     },
#     "in_ref_dict": {
#         "q1": [
#             "The additional information you would need is to describe the four samples you are using because it doesn't say which samples to use in the procedure. You would also need to know to determine the difference in mass because the procedure only tells you to find the starting and ending mass. You would also need the samples to dry for more than 30 minutes to get better results because the original results didn't have a large difference in mass.",
#             "To replicate this experiment you would need to have a list of materials so you would know which samples to use, you need to know how large the samples are, and you need to know why you are doing the experiment.",
#             "The additional information that you would need in order to replicate the experiment, is the amount of vinegar that you need to pour in the containers, how much of the sample that you will use and what will you use to determine the mass of the sample.",
#             "After reading the group' procedure I did not know how much vinegar they would be pouring into the containers. This group also did not state the starting time at which they added the vinegar. This group also did not state the reason the data, they just said to determine it."
#         ],
#         "q2": [
#             "A) Based on the data given, in the second trial, the plastics stretched more than the first. Also, plastic type B and D stretched the most in both trials. ^p B)Two ways the student could have improved their experimental design would be more specific with the procedure and try more trials to average out the results.",
#             "a.Based on the data I concluded that plastic B was the best plastic in trial 1 it measured 22 mm and trial it measured 23mm meaning it was the sturdiest plastic. ^p b. The student could have measured the plastic before doing the experiment, making it a free trial, and the students could have added the weights and see how much weight it could hold before it fell to the floor instead of waiting for 5 minutes.",
#             "The conclusion based on the student data is that plastic type D is the least stretchable and type A is the most stretchable. ^p To improve the experiment the students should have add more trials and also tested different amounts of weights so they could see how each plastic type reached when even more weight was put on.",
#             "A) On the trial A,B,C and D stretched quiet long and plastic B is the most longest so plastic B is the best from all. On the second trial, the result is not a lot difference from the first trial, plastic A,B and C stretched 1.2 mm more and plastic D still the same. B) Students should put the original measurement for all the plastics and put in the data table. The students should leave the weights on the clamp to hang there longer than 5 minutes to see if those plastics could stretched even more."
#         ],
#         "q5": [
#             "1. mRNA leaves the nucleus and travels to the ribosomes.2. Once in the ribosomes, the mRNA gets turned into tRNA.3. The tRNA is gathered by the ribosomes to see what the amino acid sequence is.4. The right things are given to the cell to make proteins.",
#             "First, mRNA leaves the nucleus after being transcribed from half a single strand of DNA. Then the small and large ribosomes come attach to the RNA to translate it. The codons are then translated into a certain amino acid and the small and large ribosomes pull the needed amino acid over and then slide to the next codon. This happens multiple times until there is a long chain of amino acids that make a protein.",
#             "The mRNA leaves the nucleus and to the ribosome.  There it gives the message to start protein synthesis.  The protein recieves the messages and the ribosome begins to synthesis it.",
#             "the mRNA leaves the nucleas and goes to tRNA which transfers the codons and anticodons then which gets translated into a sequence which produces amino acids and then in the sequence makes proteins."
#         ],
#         "q6": [
#             "Cells use the process called diffusion.  Diffusion is used to move the substances across the cell.Osmosis is used to move water across the cell. Translation occurs to move substances.  Transciption also moves the substances across the cell membrane.",
#             "Passive transport, which lets substances across the cell all the time.  Active transport, lets substances move across the cell as well, but active transport isn't used all the time.  Diffusion, which is the movement of higher concentrations to lower concentrations.",
#             "Cells have a selective membrane which only allow certain things to enter and leave the cell. It controls, for example, how much water leaves and enters the cell. Cells also use proteins as means to transport things through the cell to other cells.",
#             "Osmosis is the movement of water coming in or leaving the cell through the membrane. Diffusion is where the cell evens out the matter on the inside and outside of the cell."
#         ]
#     },
#     "irr_ref_dict": {
#         "q1": [
#             "After reading the group's  procedure, the group should add a hypothesis, controll, and objective.",
#             "Some additional information you need in order to replicate the experiment is more information how much time and hold in order to determine the mass of each sample. Also instead of containers use glass bottles.",
#             "1. Determine the mass of four different samples. ^p 2. Instead of pouring vinegar, pour a different kind of liquid. ^p 3. Use three different kind of containers to see what happens. ^p 4. After 24 hours, remove the samples from the containers and rinse each sample with distilled water. ^p 5. Allow the samples to sit and dry for 30 min. ^p 6. Determine the mass of each sample.",
#             "In order to duplicate this experiment, I would need to determine the starting mass, ending mass and difference in mass."
#         ],
#         "q2": [
#             "In conclusion what all of the plastic type (A,B,C,D) stretched at least a milimeter per trial. Two ways the student could have improved the experiment was to have a controlled sample for each type plastic before they were stretched and the student should have been more specific about  what type of plastic they used.",
#             "a- From looking at the student's data from their experiment, trial 2 had better results than trial 1. In trial 2, they could have done the producure more like the instructions tell them to instead of doing half. ^p b- I do not see anything that they couldhave done differently.",
#             "The table characteristic property we formulate in the table because 10 +12=22 and amount stretched (mm) T1 = total is 44 and T2=600 the total att ch 9 clamp to the bottom plastic sample.",
#             "Based on the data collected from the experiment you can conclude that plastic type D stretched the most. Validity: The students did two trials and their results from the second tool were very similar to the first trial. One way the student could of improved the experiment is adding more weight to see if they could of stretched further. Another way to improve the experiment is by using more then one type of plastic."
#         ],
#         "q5": [
#             "1. the protein gets carried to the necleus2. there the protein gets copied3. New dna is formed4. the protein is used for engergy",
#             "The mRNA leaves the nucleus.The mRNA goes to the tRNA and transcribes its information.The tRNA goes to a ribosome.The tRNA translates onto the rRNA and begins making proteins.",
#             "tRNA, mRNA, RNA, dRNA",
#             "anaphase, metaphase, telophase, prophase"
#         ],
#         "q6": [
#             "Three processes used by cells to control the movement of substances across the cell membrane are when the cell membrane uses proteins to allow substances through the membrane, when small particles enter through the cell membrane, and when particles too large to enter the membrane through proteins use enzymes to make the particles smaller.",
#             "They use the cytoplasm to move substances to their right place,",
#             "diffusion, osmosis, active transport",
#             "mitosis"
#         ]
#     },
#     "q_context_dict": {
#         "q1": "A group of students wrote the following procedure for their investigation.\nProcedure:\n1. Determine the mass of four different samples.\n2. Pour vinegar in each of four separate, but identical, containers.\n3. Place a sample of one material into one container and label. Repeat with remaining samples, placing a single sample into a single container.\n4. After 24 hours, remove the samples from the containers and rinse each sample with distilled water.\n5. Allow the samples to sit and dry for 30 minutes.\n6. Determine the mass of each sample.\nThe students’ data are recorded below.\nSample: Marble\nStarting Mass (g): 9.8\nEnding Mass (g): 9.4\nDifference in Mass (g): -0.4\nSample: Limestone\nStarting Mass (g): 10.4\nEnding Mass (g): 9.1\nDifference in Mass (g): -1.3\nSample: Wood\nStarting Mass (g): 11.2\nEnding Mass (g): 11.2\nDifference in Mass (g): 0.0\nSample: Plastic\nStarting Mass (g): 7.2\nEnding Mass (g): 7.1\nDifference in Mass (g): -0.1",
#         "q2": "Prompt—Polymer Investigation\nA student performed the following investigation to test four different polymer plastics for stretchability.\nProcedure:\n1. Take a sample of one type of plastic, and measure its length.\n2. Tape the top edge of the plastic sample to a table so that it is hanging freely down the side of the table.\n3. Attach a clamp to the bottom edge of the plastic sample.\n4. Add weights to the clamp and allow them to hang for five minutes.\n5. Remove the weights and clamp, and measure the length of the plastic types.\n6. Repeat the procedure exactly for the remaining three plastic samples.\n7. Perform a second trial (T2) exactly like the first trial (T1).\nThe student recorded the following data from the investigation.\nPlastic Type: A\nT1 (mm): 10\nT2 (mm): 12\nPlastic Type: B\nT1 (mm): 22\nT2 (mm): 23\nPlastic Type: C\nT1 (mm): 14",
#         "q5": "mRNA exits the nucleus and travels to the ribosome or rough ER, where it is read in codons. tRNA with complementary anticodons brings amino acids, which are linked together starting at a START codon and continue until a STOP codon is reached, forming a protein.",
#         "q6": "The cell membrane controls movement of substances through selective permeability. Substances can move passively (without energy) via diffusion, osmosis (water), or facilitated diffusion (through membrane pathways). Active transport requires energy to move substances against the concentration gradient, often using pumps like sodium-potassium pumps. Large molecules move through membrane-assisted transport, including exocytosis (out), endocytosis (in), phagocytosis (solids), and pinocytosis (liquids). Protein channels also help specific substances cross the membrane."
#     },
#     "q_text_dict": {
#         "q1": "After reading the group’s procedure, describe what additional information you would need in order to replicate the experiment. Make sure to include at least three pieces of information.",
#         "q2": "A) Draw a conclusion based on the student’s data. B) Describe two ways the student could have improved the experimental design and/or validity of the results.",
#         "q5": "Starting with mRNA leaving the nucleus, list and describe four major steps involved in protein synthesis.",
#         "q6": "List and describe three processes used by cells to control the movement of substances across the cell membrane."
#     }
# }