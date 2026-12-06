# Independent ordinary-count Poisson main-effects fit on allowed cells.
arguments <- commandArgs(trailingOnly=TRUE)
data <- read.csv(arguments[[1]], stringsAsFactors=FALSE)
fit_row <- function(i) {
    row <- data[i, ]
    x <- matrix(as.double(strsplit(row$counts, ";", fixed=TRUE)[[1]]),
                row$rows, row$columns, byrow=TRUE)
    allowed <- which(x > 0, arr.ind=TRUE)
    observed <- x[allowed]
    # Use an explicit design so an active axis with one level is valid.
    design <- cbind(outer(allowed[,1], seq_len(nrow(x)), "=="),
                    outer(allowed[,2], seq_len(ncol(x)), "=="))
    fit <- glm.fit(design, observed, family=poisson(),
                   control=glm.control(epsilon=1e-11, maxit=100), intercept=FALSE)
    if (!fit$converged) stop(paste(row$family,row$case,row$pair)); stopifnot(all(fit$fitted.values>0))
    expect <- x
    expect[allowed] <- fit$fitted.values
    stopifnot(max(abs(rowSums(x)-rowSums(expect))) < 1e-9,
              max(abs(colSums(x)-colSums(expect))) < 1e-9)
    df <- fit$df.residual
    exact <- df == 0
    if (row$family == "missing" && row$case == "both_domains_with_missing") {
        product <- outer(c(3, 3, 2), c(4/3, 1, 2/3))
        stopifnot(all(x[allowed] == product[allowed]))
        exact <- TRUE
    }
    g <- if (exact) 0 else fit$deviance
    pearson <- if (exact) 0 else sum((observed - fit$fitted.values)^2 / fit$fitted.values)
    probability <- function(stat) if (df == 0) NA_real_ else pchisq(stat, df, lower.tail=FALSE)
    c(df=df, LRT=g, "p(LRT)"=probability(g), v=sqrt(pearson/(sum(x)*(min(dim(x))-1))),
       "p(v)"=probability(pearson))
}
result <- as.data.frame(t(vapply(seq_len(nrow(data)), fit_row, numeric(5))))
write.csv(cbind(data, result), arguments[[2]], row.names=FALSE, na="NaN")
