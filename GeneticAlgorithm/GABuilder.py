from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm

class GABuilder:
    def __init__(self, inits, selections, crossovers, mutations, terminations,
                 rand_seed, population_size, mut_prob,
                 gene_mut_prob, mut_strength, selection_percent, dim=1, solution_constraint=(-1e6, 1e6)):
        # Operators
        self.inits = inits
        self.selections = selections
        self.crossovers = crossovers
        self.mutations = mutations
        self.terminations = terminations

        # configs
        self.rand_seed = rand_seed
        self.population_size = population_size
        self.dim = dim
        self.solution_constraint = solution_constraint
        self.mut_prob = mut_prob
        self.gene_mut_prob = gene_mut_prob
        self.mut_strength = mut_strength
        self.selection_percent = selection_percent

    def get_algorithms(self):
        all_combinations = self.create_all_combinations([
            self.inits,
            self.selections,
            self.crossovers,
            self.mutations,
            self.terminations
        ])

        algorithms = []
        for initialization, selection, crossover, mutation, termination in all_combinations:
            algorithms.append(
                GeneticAlgorithm(initialization=initialization,
                                selection=selection, 
                                crossover=crossover,
                                mutation=mutation,
                                termination=termination,
                                algorithm_id=len(algorithms)+1,
                                rand_seed=self.rand_seed,
                                population_size=self.population_size,
                                dim=self.dim,
                                solution_constraint=self.solution_constraint,
                                mut_prob=self.mut_prob,
                                gene_mut_prob=self.gene_mut_prob,
                                mut_strength=self.mut_strength,
                                selection_percent=self.selection_percent
                                )
            )
        
        return algorithms
    
    def create_all_combinations(self, arrays):
        if len(arrays) == 1:
            return [[i] for i in arrays[0]]
        elif len(arrays) > 1:
            all_combos = self.create_all_combinations(arrays[:-1])
            new_combos = []

            for i in arrays[-1]:
                for combo in all_combos:
                    new = combo.copy()
                    new.append(i)
                    new_combos.append(new)
            
            return new_combos