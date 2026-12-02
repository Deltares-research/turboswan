package buildTypes

import jetbrains.buildServer.configs.kotlin.*
import jetbrains.buildServer.configs.kotlin.buildFeatures.sshAgent
import jetbrains.buildServer.configs.kotlin.buildSteps.script

object DeployTrainingImage : BuildType({
    name = "Deploy training image to Snellius"
    description = "Convert a Harbor training image to Apptainer SIF and upload it using SCP."

    params {
        param("env.CONTAINER_REGISTRY", "containers.deltares.nl")
        param("env.CONTAINER_PROJECT", "turboswan")
        param("env.CONTAINER_REPO", "training")
        param("env.IMAGE_TAG", "dev-0.1.0-fab4c90")
        param("env.SIF_PATH", "%teamcity.build.tempDir%/turboswan-training-%env.IMAGE_TAG%.sif")
        param("env.SCP_HOST", "surf.snellius.nl")
        text("env.SCP_USER", "", label = "SSH username", display = ParameterDisplay.PROMPT,
            regex = "[A-Za-z0-9_][A-Za-z0-9_.-]*", validationMessage = "Enter the destination SSH username.")
        param("env.SCP_DIRECTORY", "/projects/prjs1027/apptainer")
        text("SSH_KEY_NAME", "", label = "TeamCity uploaded SSH key name",
            display = ParameterDisplay.PROMPT, allowEmpty = false)
        param("env.APPTAINER_DOCKER_USERNAME", "robot${'$'}turboswan+teamcity")
        password("env.APPTAINER_DOCKER_PASSWORD", "credentialsJSON:23ce9e20-1815-4518-9260-6e3fae770113")
    }

    steps {
        script {
            name = "Pull Apptainer image"
            id = "Pull_Apptainer_image"
            scriptContent = """
                #!/usr/bin/env bash
                set -euo pipefail

                IMAGE="${'$'}CONTAINER_REGISTRY/${'$'}CONTAINER_PROJECT/${'$'}CONTAINER_REPO:${'$'}IMAGE_TAG"

                echo "Converting ${'$'}IMAGE to ${'$'}SIF_PATH"
                apptainer pull --disable-cache "${'$'}SIF_PATH" "docker://${'$'}IMAGE"
            """.trimIndent()
        }
        script {
            name = "Upload Apptainer image"
            id = "Upload_Apptainer_image"
            scriptContent = """
                #!/usr/bin/env bash
                set -euo pipefail
                echo "Uploading ${'$'}SIF_PATH to ${'$'}SCP_HOST:${'$'}SCP_DIRECTORY"
                scp -B -o StrictHostKeyChecking=yes \
                    "${'$'}SIF_PATH" \
                    "${'$'}SCP_USER@${'$'}SCP_HOST:${'$'}{SCP_DIRECTORY%/}/"
            """.trimIndent()
        }
    }

    features {
        sshAgent {
            teamcitySshKey = "%SSH_KEY_NAME%"
        }
    }

    requirements {
        contains("teamcity.agent.jvm.os.name", "Linux")
    }
})
