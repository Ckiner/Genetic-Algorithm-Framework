from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
from GeneticAlgorithm.GABuilder import GABuilder
from GeneticAlgorithm.Operators import Initialization, Selection, Crossover, Mutation, Termination
import Functions
import numpy as np


inits = [Initialization.RandomInitialization, Initialization.GridInitialization]
selections = [Selection.RankSelection, Selection.ProportionalSelection]
crossovers = [Crossover.RandomMaskCrossover, Crossover.TwoPointCrossover, Crossover.UNDXCrossover]
mutations = [Mutation.GaussianMutation, Mutation.UniformRandomResetMutation]
terminations = [Termination.MaxEpochTermination, Termination.MixedTermination]

RAND_SEED = 100,
POPULATION_SIZE = 500
MUT_PROB = 0.4
GENE_MUT_PROB = .2
MUT_STRENGTH = 2
SELECTION_PERCENT = .25
PATH = "Output_Data\\"

# Build all 48 algorithms
builder = GABuilder(
    inits=inits,
    selections=selections,
    crossovers=crossovers,
    mutations=mutations,
    terminations=terminations,
    rand_seed=RAND_SEED,
    population_size=POPULATION_SIZE,
    mut_prob=MUT_PROB,
    gene_mut_prob=GENE_MUT_PROB,
    mut_strength=MUT_STRENGTH,
    selection_percent=SELECTION_PERCENT,
    dim=2
)

algs = builder.get_algorithms()
print(f"Generated {len(algs)} algorithms")

def create_appendix(algorithms):
    with open(PATH + "appendix.txt", "w+") as file:
        for alg in algorithms:
            file.writelines(alg.get_description())

create_appendix(algs)

funcs = [
    (Functions.RastriginFunction, "Rastrigin", (-5.12, 5.12)),
    (Functions.SphereFunction, "Sphere", None),
    (Functions.RosenbrockFunction, "Rosenbrock", None)
]


for func, name, constraints in funcs:
    lines = []
    for alg in algs:
        print(f"Running GA{alg.config['algorithm_id']} on {name} function")
        if constraints is not None:
            alg.config["solution_constraints"] = constraints
        else:
            alg.config["solution_constraints"] = (-1e6, 1e6)

        alg.run(func)

        # Output results
        file_name = f"{name}_{alg.config['algorithm_id']}.csv"

        with open(PATH + file_name, "w+") as file:
            file.write("max,min,mean,std\n")

            for stats in alg.state_data["stats"]:
                line = f"{stats['max_fitness']},{stats['min_fitness']},{stats['mean_fitness']},{stats['std_dev']}\n"
                file.write(line)
        
        final_line = f"{alg.config['algorithm_id']}," + line
        lines.append(final_line)
        alg.reset_state()
    
    with open(PATH + f"{name}_results.csv", "a+") as file:
        file.write("alg_id,max,min,mean,std\n")
        file.writelines(lines)