from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm
from GeneticAlgorithm.GABuilder import GABuilder
from GeneticAlgorithm.Operators import Initialization, Selection, Crossover, Mutation, Termination

inits = [Initialization.RandomInitialization, Initialization.GridInitialization]
selections = [Selection.RankSelection, Selection.ProportionalSelection]
crossovers = [Crossover.RandomMaskCrossover, Crossover.TwoPointCrossover, Crossover.UNDXCrossover]
mutations = [Mutation.GaussianMutation, Mutation.UniformRandomResetMutation]
terminations = [Termination.MaxEpochTermination, Termination.MixedTermination]

RAND_SEED = 100,
POPULATION_SIZE = 50,
MUT_PROB = 0.3
GENE_MUT_PROB = .15
MUT_STRENGTH = 2
SELECTION_PERCENT = .25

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
    selection_percent=SELECTION_PERCENT
)

algs = builder.get_algorithms()
print(f"Generated {len(algs)} algorithms")

def print_description(desc):
    for item in desc:
        print(item)

for alg in algs:
    print_description(alg.get_description())