using Documenter
using Xisto

makedocs(;
    sitename="Xisto.jl",
    modules=[Xisto],
    pages=[
        "Home" => "index.md",
        "Getting started" => "tutorial.md",
        "How a fit works" => "concepts.md",
        "Defining a fit" => "guide.md",
        "The run directory" => "outputs.md",
        "Examples" => "examples.md",
        "API reference" => "api.md",
        "Internals" => "internals.md",
    ],
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true",
                           size_threshold=512 * 2^10),
    checkdocs=:exports,
)

deploydocs(; repo="github.com/greener-group/Xisto.jl.git", devbranch="main", push_preview=true)
